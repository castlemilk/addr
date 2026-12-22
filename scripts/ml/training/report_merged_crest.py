"""Publish the measured comparison and reference-only corrections for inspected roof crests."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from PIL import Image

from . import confirm_paired_crest as final
from . import evaluate_crest_fragment_merge as joined

base = final.first
old, data, OUT = base.old, base.data, base.OUT


def survey_corrections():
    """One registered physical ridge per surveyed mark, regardless of fragment multiplicity."""
    rows = old.read(final.OUT / "skipped-ends.json")["trials"]
    targets = [r for r in rows if r["category"] == "skipped"]
    sources = {r["id"]: (k, r) for k, r in base.previous.test.cohorts()["previous-174"]}
    refs = base.previous.roofs.parent.roofs.parent.judge.references(
        [sources[uid] for uid in sorted({r["id"] for r in targets})]
    )
    crests = defaultdict(list)
    for r in targets:
        crests[r["id"], r["mark"]].append(r)
    results = []
    total = 0
    for (uid, index), cases in sorted(crests.items()):
        mark = refs[uid][1][index]
        if mark["kind"] != "ridge":
            raise ValueError("Survey mark is not a crest")
        sides = sorted({r["markEnd"] for r in cases})
        for trial in cases:
            if not np.allclose(trial["targetPixels"], mark["points"][trial["markEnd"]], atol=2e-5):
                raise ValueError("Survey end disagrees with historical source")
        k, row = sources[uid]
        results.append(
            dict(
                id=uid,
                registeredMark=index,
                kind="ridge",
                points=mark["points"],
                verifiedEnds=sides,
                originalModelSlots=sorted({r["sourceSlot"] for r in cases}),
                image=row["image"],
                metresPerPixel=row["metresPerPixel"],
                source="Registered Swiss roof survey",
                role="reference-only",
            )
        )
        total += len(sides)
    if len(targets) != 18 or total != 14:
        raise ValueError("Physical endpoints no longer match the archived review")
    automatic = {
        r["id"]: r for r in old.corpus.records(final.OUT / "drawings.jsonl") if r["id"] in sources
    }
    reviewed = []
    for uid in sorted({r["id"] for r in results}):
        d = automatic[uid]
        lines = d["after"]
        assigned, _ = base.previous.test.ridge_matches(lines, refs[uid][1], d["g"])
        modified = list(lines)
        changes = []
        for r in [r for r in results if r["id"] == uid]:
            mark = r["registeredMark"]
            loc = next((i for i, v in assigned.items() if v == mark), None)
            if loc is None:
                # The survey supplies an independently measured whole ridge. Preserve
                # a neighbouring line already assigned to a different surveyed crest.
                slots = [
                    q["outputSlot"] for q in crests[uid, mark] if q["outputSlot"] not in assigned
                ]
                loc = max(
                    slots,
                    key=lambda j: float(np.linalg.norm(np.diff(lines[j]["points"], axis=0))),
                    default=len(modified),
                )
            traced = dict(
                kind="ridge",
                points=r["points"],
                source="registered Swiss roof survey",
                registeredMark=mark,
            )
            if loc == len(modified):
                modified.append(traced)
                action = "added-surveyed-ridge"
            else:
                modified[loc] = traced
                action = "replaced-with-surveyed-ridge"
            assigned[loc] = mark
            changes.append(
                dict(slot=loc, action=action, verifiedEnds=r["verifiedEnds"], registeredMark=mark)
            )
        reviewed.append(
            dict(
                id=uid,
                image=sources[uid][1]["image"],
                metresPerPixel=d["g"],
                lines=modified,
                changes=changes,
            )
        )
    old.corpus.save(
        OUT / "survey-corrected-drawings.json",
        dict(
            role="reviewed reference geometry",
            scored=False,
            automaticDrawingsHash=base.model.whole.sha(final.OUT / "drawings.jsonl"),
            roofs=reviewed,
        ),
    )
    old.corpus.save(
        OUT / "reviewed-stops.json",
        dict(
            sourceRun=data.PARENT.name,
            flaggedFragments=len(targets),
            verifiedDistinctStops=total,
            distinctCrests=len(results),
            roofs=len({r["id"] for r in targets}),
            reviewedCrests=results,
            use="Registered comparison geometry. Excluded from all training, selection and automated scores in this run.",
        ),
    )


def skipped_decisions():
    """Explain each observed rejection after prediction, without retuning the confidence cutoff."""
    trials = [
        q for q in old.read(final.OUT / "skipped-ends.json")["trials"] if q["category"] == "skipped"
    ]
    base_rows = base.parent_rows()
    images = {r["id"]: (k, r) for k, r in base.previous.test.cohorts()["previous-174"]}
    model = base.model
    outcomes = []
    for q in trials:
        uid = q["id"]
        k, row = images[uid]
        img, shell, g = old.fit.field.photo_roof(k, row)
        baseline = base_rows[uid]
        slot = q["previousOutputSlot"]
        groups = model.original_members(
            baseline["upstream"], {int(k): v for k, v in baseline["mapping"].items()}, g
        )
        m = groups[slot]
        frame = model.Frame(img, shell, g)
        result = model.inspect(frame, baseline["lines"], slot, m)
        if result is None:
            continue
        a, b, _, pred = result
        side = q["end"]
        target = np.array(q["targetPixels"]) * g
        candidates = (a, b)[side]
        distances = np.linalg.norm(candidates.points - target, axis=1)
        correct = np.flatnonzero(distances <= 0.5)
        scores = pred[3 + side]
        best = correct[np.argmax(scores[correct])] if len(correct) else None
        cutoff = model.policy()["merged" if len(m) > 1 else "other"]
        outcomes.append(
            dict(
                id=uid,
                sourceSlot=q["sourceSlot"],
                kind=q["stop"],
                correctCandidate=best is not None,
                incumbentScore=float(scores[0]),
                bestCorrectScore=float(scores[best]) if best is not None else None,
                correctCandidateErrorM=float(distances[best]) if best is not None else None,
                hasMergedInput=len(m) > 1,
                cutoff=cutoff,
            )
        )
    old.corpus.save(
        OUT / "skipped-decisions.json",
        dict(
            trials=outcomes,
            belowThreshold=sum(
                r["bestCorrectScore"] is not None and r["bestCorrectScore"] < r["cutoff"]
                for r in outcomes
            ),
        ),
    )


def figure():
    packet = old.read(final.OUT / "true-stop.json")
    pic = Image.open(packet["sourceImage"]["path"]).convert("RGB")
    ref = np.array(packet["surveyPixels"])
    tip = ref[1]
    before = np.array(packet["before"]["pointsNorthSouth"])
    after = np.array(packet["automatic"]["pointsNorthSouth"])
    saved = np.array(packet["surveyCorrected"]["pointsNorthSouth"])
    fig, axes = plt.subplots(
        1, 4, figsize=(13, 4.2), width_ratios=[1.1, 1, 1, 1], facecolor="#f7f6f1"
    )
    fig.subplots_adjust(left=0.025, right=0.976, bottom=0.09, top=0.78, wspace=0.10)
    fig.text(
        0.025,
        0.967,
        "Where the merged ridge stops",
        va="top",
        weight="bold",
        fontsize=19,
        color="#18342f",
    )
    fig.text(
        0.025,
        0.868,
        "Original aerial at 10 cm per pixel.  The gold cross marks the independently surveyed stop.",
        fontsize=10.8,
        color="#29423d",
    )
    crops = (tip[0] - 33, tip[1] - 50, 68, 87)
    titles = ["Original aerial", "Previous model", "Two-end model", "Saved correction"]
    notes = [
        "Box shows the detail",
        "2.52 m past the stop",
        "0.34 m short along the crest",
        "Ends at the surveyed stop",
    ]
    colors = ["#fff", "#ff8066", "#45dfc1", "#45dfc1"]
    halo = [patheffects.Stroke(linewidth=3.4, foreground="#122324"), patheffects.Normal()]
    for j, ax in enumerate(axes):
        ax.imshow(pic, interpolation="nearest")
        ax.set_title(titles[j], loc="left", fontsize=12, fontweight="bold", color="#18342f", pad=5)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if j == 0:
            ax.add_patch(Rectangle(crops[:2], *crops[2:], fill=False, edgecolor="#ffd568", lw=1.5))
            ax.set_xlim(35, 215)
            ax.set_ylim(270, 34)
        else:
            ax.set_xlim(crops[0], crops[0] + crops[2])
            ax.set_ylim(crops[1] + crops[3], crops[1])
            p = (before, after, saved)[j - 1]
            ax.plot(*p.T, color=colors[j], lw=2.1, path_effects=halo)
            ax.plot(*p[1], "o", mec="#152b27", mfc=colors[j], ms=7, mew=1.1)
            ax.plot(*tip, marker="+", mew=1.8, ms=14, color="#ffdb63", path_effects=halo)
        ax.text(0, -0.065, notes[j], transform=ax.transAxes, color="#18342f", fontsize=9.6)
    fig.savefig(OUT / "true-stop-comparison.png", dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


def fresh_merges():
    fresh = {r["id"]: r for split in joined.SPLITS for r in data.enrollment(split)}
    draws = [
        d
        for d in old.corpus.records(final.OUT / "drawings.jsonl")
        if d["id"] in fresh and any(q["mergedFragments"] > 1 for q in d["checks"])
    ]
    marks = base.previous.previous.survey_refs([fresh[d["id"]] for d in draws])
    out = []
    for d in draws:
        refs = marks[d["id"]][1]
        for q in d["checks"]:
            if q["mergedFragments"] <= 1:
                continue
            slot = q["outputSlot"]
            metrics = {}
            for arm in ("before", "after"):
                matched, extent = base.previous.test.ridge_matches(d[arm], refs, d["g"])
                index = matched.get(slot)
                metrics[arm] = dict(
                    surveyMark=index,
                    signedBeyondM=extent[index].tolist() if index is not None else None,
                    points=d[arm][slot]["points"],
                )
            out.append(
                dict(id=d["id"], original=fresh[d["id"]]["image"], ends=q["ends"], **metrics)
            )
    old.corpus.save(OUT / "fresh-merged-ridges.json", out)


def guards():
    source = old.read(data.PARENT / "junction/rechecks.json")
    ds = {r["id"]: r for r in old.corpus.records(final.OUT / "drawings.jsonl")}
    parallel = []
    for q in source["falseParallels"]:
        x = ds[q["id"]]
        slot = q["after"]["sourceSlot"]
        if not np.allclose(x["before"][slot]["points"], q["after"]["points"]):
            raise ValueError("Wrong parallel segment")
        parallel.append(
            dict(
                id=x["id"],
                slot=slot,
                matchBefore=q["after"]["matchedMark"],
                sameGeometry=x["before"][slot]["points"] == x["after"][slot]["points"],
            )
        )
    g = source["greenville"]
    d = ds[g["id"]]
    slot = next(i for i, v in enumerate(d["before"]) if v == g["after"])
    old.corpus.save(
        OUT / "regressions.json",
        dict(
            falseParallelRidges=parallel,
            greenville=dict(
                id=d["id"], prior=d["before"][slot]["points"], current=d["after"][slot]["points"]
            ),
        ),
    )


def metric_table(pairs):
    rows = [
        "| Roofs and drawing | Missed lines | Confirmed false lines | Marked length covered |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, x in pairs:
        rows.append(
            f"| {label} | {x['missed']:,} | {x['confirmedFalse']:,} | {x['coveredM']:,.2f} m |"
        )
    return "\n".join(rows)


def publish():
    final.frozen()
    joined.frozen()
    figure()
    survey_corrections()
    skipped_decisions()
    guards()
    fresh_merges()
    p = old.read(final.OUT / "scores.json")
    s = p["metrics"]
    experiment = old.read(joined.OUT / "scores.json")
    total = s["all-fresh"]
    extra = experiment["metrics"]["all-fresh"]["after"]
    delta = total["after"]["unsupportedRidgeM"] - total["before"]["unsupportedRidgeM"]
    corrections = old.read(OUT / "reviewed-stops.json")
    audit = old.read(OUT / "skipped-decisions.json")
    lines = [
        "# Both ends of a merged roof ridge",
        "",
        "The previous model carried the southern end of a longer fragment 2.52 m into the adjoining roof section. The two-end model finds the transverse seam and trims the line. Its southern end lands 0.34 m short along the ridge and 0.40 m from the registered mark in plan. The northern end stays 0.06 m from its mark. The saved review drawing places the southern endpoint exactly on the survey.",
        "",
        "![Original aerial, previous model, automatic correction and saved survey correction](true-stop-comparison.png)",
        "",
        "## Fresh aerials",
        "",
        metric_table(
            [
                ("902 fresh Swiss roofs · previous", total["before"]),
                ("902 fresh Swiss roofs · two-end model", total["after"]),
                ("365 independent confirmation roofs · previous", s["extension"]["before"]),
                ("365 independent confirmation roofs · two-end model", s["extension"]["after"]),
                ("6 Mooroolbark human-edited roofs · previous", s["mooroolbark"]["before"]),
                ("6 Mooroolbark human-edited roofs · two-end model", s["mooroolbark"]["after"]),
            ]
        ),
        "",
        f"The 365 roofs form the final subset of the 902. Across all 902, {total['before']['shortCount']} matched ridge ends stopped over 0.50 m short before and {total['after']['shortCount']} after. Overshoots over 0.50 m numbered {total['before']['overshootCount']} before and {total['after']['overshootCount']} after. Unsupported drawn ridge length increased by {delta:.2f} m. Only two of the 902 roofs triggered the earlier model’s merge. Both underwent the new check and kept all four endpoint coordinates. [The two fresh merged ridges](fresh-merged-ridges.json). The known 2.52 m case belongs to an earlier holdout and is outside that total.",
        "",
        "Misses and false lines count one-to-one matches by fold type. Covered length measures how much of the marked roof lines lies near a correctly oriented drawing. A partial line can contribute covered metres while still missing the line-level match. The local edits are partial, so the false-line count includes only confirmed errors. Both arms recorded an empty drawing on one enrolled roof where the upstream face partition failed. Its marked lines are included as misses.",
        "",
        "## The 18 skipped endpoints",
        "",
        f"All 18 still had a candidate within 0.50 m. The automatic drawing selected zero on those fragments. The three already correct ends remained correct. Those 18 fragment-level flags refer to 14 distinct surveyed stops on {corrections['distinctCrests']} ridges across {corrections['roofs']} roofs. A separate existing model fragment already matched one of the 14. The reference overlay records each physical ridge once. On {audit['belowThreshold']} of the 18 traces, even the highest-scoring correct candidate fell below the learned acceptance threshold. [Model confidence by stop](skipped-decisions.json) · [Saved survey-corrected drawings for the 13 roofs](survey-corrected-drawings.json) · [Reviewed survey stops](reviewed-stops.json) · [Per-fragment errors and candidate distances](paired-confirmation/skipped-ends.json)",
        "",
        "## Training and release decision",
        "",
        "The endpoint and line-pair models used 770 training roofs, of which 599 supplied usable training examples. Thresholds were selected on 324 separate development roofs. Some training and development examples change input fragment lengths and preserve all the original image pixels. Each fresh predictor saw the original RGB, registered eave and upstream drawing. Building IDs and image hashes were disjoint across fitting, development and evaluation. All 902 evaluation crops were checked pixel for pixel against their original orthophoto tiles. The frozen drawings were scored against the registered 3D survey after prediction.",
        "",
        f"A second model learned to join additional overlapping fragments. Its fresh result was {extra['missed']:,} misses, {extra['confirmedFalse']:,} false lines and {extra['coveredM']:,.2f} m covered. It left {extra['overshootCount']} overshoots over 0.50 m. The local prediction command defaults to the two-end check. The additional merge model is available for experiments with `--join-fragments`. On the final 365 roofs, the additional merge reduced false lines from 1,564 to 1,560 with 358 misses in both arms, and increased overshoots from 30 to 31. Both remain research models.",
        "",
        "The saved correction and per-roof results can be inspected directly. [Corrected full drawing and source image](paired-confirmation/true-stop.json) · [Per-roof comparison](paired-confirmation/per-roof.csv) · [Experimental join results](joined/scores.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def archive():
    final.frozen()
    joined.frozen()
    ml = Path(__file__).resolve().parents[1]
    sha = base.model.whole.sha
    paths = {
        p.relative_to(OUT).as_posix(): p
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    for name in (
        "merged_crest",
        "crest_fragment_merge",
        "predict_natural_crest",
        "training/merged_crest_roofs",
        "training/learn_merged_crest",
        "training/select_merged_crest",
        "training/evaluate_merged_crest",
        "training/crest_confirmation_photos",
        "training/learn_crest_fragment_merge",
        "training/evaluate_crest_fragment_merge",
        "training/confirm_paired_crest",
        "training/report_merged_crest",
        "tests/test_vicmap_merged_crest",
    ):
        paths["recipe/" + name + ".py"] = ml / (name + ".py")
    for name in ("train", "dev", *joined.SPLITS):
        paths["source-drawings/" + name + ".jsonl"] = data.WORK / (name + "-parent.jsonl")
    manifest = dict(
        schema=1,
        series="native-two-ended-crests",
        parent=data.PARENT.name,
        parentManifest=sha(data.PARENT / "manifest.json"),
        defaultModel="paired-confirmation",
        files={k: sha(v) for k, v in paths.items()},
    )

    def encode(rec):
        return (json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n").encode()

    key = hashlib.sha256(encode(manifest)).hexdigest()[:16]
    manifest["run"] = key
    dest = data.PARENT.parent / key
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "checked"
            stage.mkdir()
            for name, source in paths.items():
                fn = stage / name
                fn.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source, fn)
            (stage / "manifest.json").write_bytes(encode(manifest))
            stage.rename(dest)
    if (dest / "manifest.json").read_bytes() != encode(manifest) or any(
        sha(dest / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Immutable snapshot differs from reviewed result")
    old.corpus.save(
        OUT / "run.json",
        dict(
            run=key, manifest=str(dest / "manifest.json"), status="review", defaultModel="two-end"
        ),
    )
    print("Archived", key, len(paths), "verified files", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=("publish", "archive"))
    {"publish": publish, "archive": archive}[a.parse_args().stage]()

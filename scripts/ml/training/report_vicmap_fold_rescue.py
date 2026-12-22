"""Replay two native drawings and publish the local, historical and fresh-roof comparisons."""

import argparse
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from . import evaluate_vicmap_ridge_stops as diagnostic
from . import fieldwork_vicmap_fold_rescue as fw
from . import fit_vicmap_fold_rescue as fit
from . import guard_vicmap_fold_endpoints as ends
from . import preserve_vicmap_crest as crest
from . import rank_vicmap_crest_pairs as sides
from . import valley_span_metrics as span
from .notched_surface_corpus import encoded
from .vicmap_rescue_roofs import OUT, PARENT, corpus

CAMBRIDGE = "0ead4a2d63f58042"
CAMBRIDGE29 = "37ff5c02f77869d5"
SURVEY_PAIR = "ID_3FBE314E-C38E-4600-BD8F-23102CD6B24A"
MODELS = {
    "swiss": "Swiss",
    "vicmap": "Earlier Vicmap",
    "previous": "Previous Vicmap",
    "revised": "Revised Vicmap",
}
GROUPS = {
    "human": "6 Mooroolbark roofs with human edits",
    "historic-survey": "519 previously evaluated survey roofs",
    "ch-rescue-fresh": "First 70 new survey roofs",
    "ch-endpoint-fresh": "Next 51 new survey roofs",
    "ch-crest-fresh": "Third batch of 65 new survey roofs",
}


def figure():
    row, photo, ref, change = fw.focus()
    before = ref["arms"]["previous"]["coveredM"]
    after = ref["arms"]["revised"]["coveredM"]
    total = ref["arms"]["revised"]["markedM"]
    cream, ink, gold, teal = "#faf9f3", "#143330", "#ffce66", "#45f2df"
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.0), gridspec_kw={"width_ratios": [1.30, 1, 1]})
    fig.patch.set_facecolor(cream)
    x0, x1, y0, y1 = 21, 130, 20, 191
    with Image.open(photo) as im:
        for ax in axes:
            ax.imshow(im, interpolation="nearest")
            ax.set_axis_off()
    axes[0].add_patch(
        Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=gold, linewidth=1.6)
    )
    target = np.array(ref["points"])
    for ax, lines in zip(axes[1:], (change["before"], [change["after"]]), strict=True):
        ax.set(xlim=(x0, x1), ylim=(y1, y0))
        ax.plot(*target.T, c="#231e16", lw=3.7, linestyle=(0, (2.1, 2.1)), zorder=3)
        ax.plot(*target.T, c=gold, lw=2.4, linestyle=(0, (2.1, 2.1)), zorder=4)
        ax.scatter(
            *target.T, marker="o", facecolors="none", s=52, edgecolor=gold, linewidths=1.6, zorder=6
        )
        for q in lines:
            p = np.array(q["points"])
            ax.plot(*p.T, c="#102e30", lw=3.8, solid_capstyle="round", zorder=4)
            ax.plot(*p.T, c=teal, lw=1.9, solid_capstyle="round", zorder=5)
    joint = min(
        (
            (np.linalg.norm(np.asarray(a) - b), a)
            for a in change["before"][0]["points"]
            for b in change["before"][1]["points"]
        ),
        key=lambda p: p[0],
    )
    if joint[0] > 0.01:
        raise ValueError("Old ridge intervals do not meet")
    axes[1].scatter(*joint[1], s=27, facecolor=ink, edgecolor="white", lw=1.15, zorder=7)
    fig.subplots_adjust(left=0.035, right=0.972, top=0.787, bottom=0.186, wspace=0.07)
    fig.text(0.035, 0.92, "7 Greenville Street", size=22, weight="bold", color=ink)
    fig.text(
        0.035, 0.86, "Central ridge beside the solar panels  ·  Mooroolbark", size=12, color=ink
    )
    captions = [
        ("Original Vicmap aerial", f"{100 * row['g']:.1f} cm per original pixel"),
        ("Previous drawing", f"{before:.2f} m of the mark covered"),
        ("Revised drawing", f"{after:.2f} of {total:.2f} m covered"),
    ]
    for ax, (name, cap) in zip(axes, captions, strict=True):
        ax.set_title(name, loc="left", fontsize=12, color=ink, fontweight="bold", pad=8)
        fig.text(ax.get_position().x0, 0.126, cap, size=10, color=ink)
    fig.legend(
        handles=[
            Line2D([], [], color="#078d85", lw=2.8, label="Model ridge"),
            Line2D(
                [],
                [],
                color="#ad7a1d",
                lw=1.8,
                dashes=(2, 2),
                marker="o",
                markerfacecolor=cream,
                label="Human ridge and endpoints",
            ),
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=5,
                color=ink,
                label="Join between the old segments",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.028, 0.024),
        frameon=False,
        ncol=3,
        fontsize=9.3,
        handlelength=2.2,
        columnspacing=2,
        labelcolor=ink,
    )
    fig.savefig(OUT / "7-greenville-ridge.png", dpi=155, facecolor=cream)
    plt.close(fig)


def verify():
    final = sides.FINAL
    if (
        sides.bindings() != crest.read(final / "seal.json")
        or crest.bindings() != crest.read(crest.FINAL / "seal.json")
        or ends.bindings() != crest.read(ends.FINAL / "seal.json")
    ):
        raise ValueError("Held-out predictions changed")
    ledger = crest.read(final / "long-lines.json")["records"]
    original = {
        r["id"]: r
        for r in corpus.records(final / "drawings.jsonl")
        if r["id"] in (fw.FOCUS, CAMBRIDGE, CAMBRIDGE29)
    }
    measurements = {}
    for uid, markno in [(fw.FOCUS, 0), (CAMBRIDGE, 5), (CAMBRIDGE29, 10)]:
        f = original[uid]
        replay = sides.predict(uid)
        if replay["lines"] != f["revised"] or any(
            replay[key] != f[key]
            for key in ("edits", "blocked", "retained", "sideChoices", "chip", "g")
        ):
            raise ValueError("The ordinary native predictor disagrees with the frozen drawing")
        p = corpus.WORK / "chips" / (uid + ".png")
        mark = next(r for r in ledger if r["id"] == uid and r["mark"] == markno)
        if mark["chip"] != fit.old.sha(p) or mark["chip"] != f["chip"]:
            raise ValueError("Wrong native registration")
        arm = mark["arms"]["revised"]
        target = np.asarray(mark["points"])
        axis = (target[1] - target[0]) / np.linalg.norm(target[1] - target[0])
        drawn = np.array(arm["drawn"])
        drawn = drawn[np.argsort(drawn @ axis)]
        gaps = (drawn - target) @ axis * f["g"]
        dst = span.measure([target * f["g"]], [drawn * f["g"]])
        measurements[uid] = dict(
            mark=markno,
            kind=mark["kind"],
            markedM=arm["markedM"],
            beforeCoveredM=mark["arms"]["previous"]["coveredM"],
            coveredM=arm["coveredM"],
            alongStartShortfallM=float(gaps[0]),
            alongEndShortfallM=float(-gaps[1]),
            endpointDistanceM=(np.linalg.norm(drawn - target, axis=1) * f["g"]).tolist(),
            full=bool(dst["whole"]),
            chip=f["chip"],
            verifiedNativeReplay=True,
            accepted=f["edits"],
            blocked=f["blocked"],
            retained=f["retained"],
        )
    if (
        not measurements[fw.FOCUS]["full"]
        or original[CAMBRIDGE]["previous"] != original[CAMBRIDGE]["revised"]
        or any(
            r["arms"]["previous"]["matched"] and not r["arms"]["revised"]["matched"] for r in ledger
        )
    ):
        raise ValueError("Check the protected native lines")
    remote = crest.read(ends.FINAL / "fieldwork-verified.json")
    receipt = crest.read(ends.FINAL / "fieldwork.json")
    proposal = next(m for m in ledger if m["id"] == fw.FOCUS and m["mark"] == 0)
    annotations = remote["annotations"]
    if (
        remote["sourceSHA256"] != original[fw.FOCUS]["chip"]
        or remote["id"] != receipt["id"]
        or remote["revision"] != receipt["revision"]
        or not remote["evaluationOnly"]
        or remote["trainingEligible"]
        or len(annotations) != 1
        or annotations[0]["labelId"] != "mooroolbark-review-roof-ridge"
        or not np.allclose(
            np.asarray(annotations[0]["geometry"]["coordinates"])
            * [remote["width"], remote["height"]],
            proposal["arms"]["revised"]["drawn"],
            atol=1e-6,
            rtol=0,
        )
    ):
        raise ValueError("Fieldwork ridge does not reproduce the final native line")
    corpus.save(final / "replay.json", measurements)
    return measurements


def paired_figure():
    source = next(r for r in corpus.records(corpus.SURVEY / "test.jsonl") if r["id"] == SURVEY_PAIR)
    row = next(r for r in corpus.records(sides.FINAL / "drawings.jsonl") if r["id"] == SURVEY_PAIR)
    photo = Path(source["image"]["path"])
    marks = [fit.model.path(m) for m in source["internalLines"] if m["kind"] == "ridge"]
    if (
        len(marks) != 1
        or fit.old.sha(photo) != source["image"]["sha256"]
        or row["chip"] != source["image"]["sha256"]
    ):
        raise ValueError("Incomplete survey or wrong photo")
    reference = marks[0]
    score = span.measure(
        [reference * row["g"]], [fit.model.path(line) * row["g"] for line in row["revised"]]
    )
    if len(row["previous"]) != 2 or len(row["revised"]) != 1 or len(score["whole"]) != 1:
        raise ValueError("The retained line does not reproduce the surveyed crest")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.1), facecolor="#faf9f3")
    low, high = reference.min(0) - 22, reference.max(0) + 22
    with Image.open(photo) as im:
        for ax in axes:
            ax.imshow(im, interpolation="nearest")
            ax.set(xlim=(low[0], high[0]), ylim=(high[1], low[1]))
            ax.set_axis_off()
    for ax, lines in zip(axes[1:], (row["previous"], row["revised"]), strict=True):
        for line in lines:
            xy = fit.model.path(line)
            ax.plot(*xy.T, color="#163b39", linewidth=3.1, solid_capstyle="round")
            ax.plot(*xy.T, color="#59f3dd", linewidth=1.4, solid_capstyle="round")
        ax.plot(*reference.T, color="#ffda73", linewidth=1.1, linestyle=(0, (2.5, 3)))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.77, bottom=0.18, wspace=0.05)
    for ax, label in zip(
        axes,
        ("Survey aerial", "Previous model · two ridges", "Revised model · one ridge"),
        strict=True,
    ):
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold", color="#163b39")
    fig.text(
        0.03,
        0.90,
        "A single crest with two parallel traces",
        fontsize=18,
        fontweight="bold",
        color="#163b39",
    )
    fig.text(
        0.03,
        0.085,
        "Teal lines show model ridges. Gold dashes show the 17.66 m survey ridge.",
        fontsize=10,
        color="#163b39",
    )
    fig.savefig(OUT / "survey-parallel-ridge.png", dpi=150, facecolor="#faf9f3")
    plt.close(fig)
    return photo


def discarded():
    records = [r for r in crest.read(sides.FINAL / "long-lines.json")["records"] if r["rawOnly"]]
    result = []
    for uid in sorted({r["id"] for r in records}):
        with np.load(
            fit.optical.WORK / "additions/check" / (uid + ".npz"), allow_pickle=False
        ) as bank:
            if len(bank["truth"]) or str(bank["chip"]) != next(
                r["chip"] for r in records if r["id"] == uid
            ):
                raise ValueError("Wrong baseline candidate bank")
            n = int(bank["count"])
            g = float(bank["g"])
            x = bank["x"][:n]
            raw = bank["paths"][:n]
            length = np.linalg.norm(raw[:, 1] - raw[:, 0], axis=1) * g
            merit = (
                x[:, 67:70]
                * (0.42 + 0.58 * x[:, 70].clip(0, 1))[:, None]
                * (1 + 0.5 * np.minimum(length, 14) / 14)[:, None]
            )
            for r in [v for v in records if v["id"] == uid]:
                ii = diagnostic.pool_matches(np.array(r["points"]), raw, g)
                k = fit.model.KINDS.index(r["kind"])
                j = max(ii, key=lambda index: merit[index, k])
                rank = int((merit.max(1) > merit[j, k]).sum()) + 1
                result.append(
                    dict(
                        id=uid,
                        mark=r["mark"],
                        kind=r["kind"],
                        markedM=r["arms"]["revised"]["markedM"],
                        originalCandidates=n,
                        rawGeometryMatches=len(ii),
                        bestOriginalRankForCorrectType=rank,
                        originalLongPolicyScore=float(merit[j, k]),
                        finalMatchingChoices=r["shortlisted"],
                        previous=r["arms"]["previous"],
                        revised=r["arms"]["revised"],
                    )
                )
    corpus.save(sides.FINAL / "discarded.json", result)
    return result


def table(scores):
    rows = [
        "| Model | Misses | Confirmed false lines | Marked length covered | Full lines | Unverified drawings |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, label in MODELS.items():
        q = scores[k]
        rows.append(
            f"| {label} | {q['missed']} / {q['marked']} | {q['confirmedFalse']} | {q['coveredM']:,.2f} / {q['markedM']:,.2f} m | {q['full']} | {q['unverifiedDrawn']} |"
        )
    return "\n".join(rows)


def report(replay, diag):
    final = sides.FINAL
    scores = crest.read(final / "scores.json")
    m = replay[fw.FOCUS]
    fw_item = crest.read(ends.FINAL / "fieldwork.json")
    train = crest.read(OUT / "training.json")
    edits = crest.read(OUT / "move-training.json")
    retain = crest.read(crest.FINAL / "training.json")
    pairs = crest.read(final / "training.json")
    policy = crest.read(final / "policy.json")
    stress = crest.read(crest.FINAL / "policy.json")
    new_count = len(crest.read(final / "enrollment.json"))
    all_new = 186 + new_count
    split = crest.read(OUT / "enrollment.json")
    totals = crest.read(final / "long-lines.json")["cohorts"]
    prior = crest.read(ends.FINAL / "scores.json")["ch-endpoint-fresh"]["revised"]
    a = scores["ch-endpoint-fresh"]["revised"]
    problem = SURVEY_PAIR
    with (final / "per-roof.csv").open(newline="") as f:
        case = {r["arm"]: r for r in csv.DictReader(f) if r["id"] == problem}
    q = case["revised"]
    residual = totals["outstanding29"]
    parts = [
        "# Recovering the long ridge at 7 Greenville Street",
        f"The revised Vicmap model draws one crest beside the solar panels. It covers {m['coveredM']:.2f} m of the {m['markedM']:.2f} m human ridge, up from {m['beforeCoveredM']:.2f} m. Measured along the human line, the ends fall {m['alongStartShortfallM']:.2f} m short near the street and {m['alongEndShortfallM']:.2f} m short at the other end. The native Fieldwork proposal is open for human review. [Edit the ridge in Fieldwork]({fw_item['url']})",
        "![Original Vicmap aerial and the central ridge before and after training](7-greenville-ridge.png)",
        "## What changed in the drawing",
        "The old selection treated two ridge fragments meeting end to end as separate obstacles. The new model can replace them together when they follow the same straight crease. It compares the roof surface on each side, checks both ends for supporting geometry and preserves a line that stops at a crossing ridge. At Greenville, two proposed hips ended in open space and were rejected. At 24 Cambridge Road, a replacement would have moved the established end of a valley 3.18 m and carried it through a short ridge. The model keeps the previous 4.56 m of the 5.18 m valley. The 3.43 m ridge previously recovered at 29 Cambridge also survives. [Three native Vicmap replays](pair-check/replay.json)",
        f"The fold classifier learned from {train['samples']:,} line examples on {len(train['roofs'])} separate roofs, including {train['nativeRoofs']} native Vicmap roofs. A second model learned the effect of {edits['examples']:,} proposed drawing changes across {len(edits['contributingRoofs'])} contributing training roofs. A third estimated which existing lines agree with the marked fold from {retain['examples']:,} existing lines on {len(retain['roofs'])} fitting roofs, with {retain['positive']:,} positive examples. The fit populations overlap. Only the development roofs selected drawing thresholds ({len(split['dev'])} roofs). Existing photographs and map-derived geometric features were used for training. Google imagery was reserved for review.",
        "## Duplicate removal",
        f"On the second survey batch, cleanup removed both approximately 17.6 m traces of a single crest. The endpoint-only revision lost the full ridge. The first retention model drew the offset member of the pair, covered 17.36 m and missed the one-to-one match. The final rule kept a single line covering {float(q['coveredM']):.2f} m of the {float(q['markedM']):.2f} m surveyed ridge, with {q['missed']} misses and {q['confirmedFalse']} false lines. Across those 51 roofs, the endpoint-only revision covered {prior['coveredM']:.2f} m with {prior['confirmedFalse']} false lines and {prior['missed']} misses. The final version covered {a['coveredM']:.2f} m with {a['confirmedFalse']} false lines and {a['missed']} misses. The retention test simulated removing {stress['stressPairs']} actual pairs from {stress['stressRoofs']} complete development roofs. Both members of each pair were selected from existing drawings before opening the marks. A dedicated pair ranker trained on {pairs['examples']:,} comparisons from {len(pairs['roofs'])} separate roofs. On {policy['developmentPairs']} distinguishable development pairs, the strongest dedicated variant chose the better side {max(v['correct'] for k, v in policy['scores'].items() if k not in ('previous', 'optical'))} times. The retention model chose it {policy['scores']['previous']['correct']} times. The independently trained image-and-geometry fold classifier chose it {policy['scores']['optical']['correct']} times and supplies the final decision. [Retention calibration](crest-check/policy.json) · [Side selection](pair-check/policy.json)",
        "## Comparison against fixed references",
        "The previous Vicmap control is the model that recovered the 24 Cambridge valley. The earlier Vicmap and Swiss controls use the same native inputs on each test roof. Misses use a one-to-one match of the correct fold type. Covered length includes partial agreement within the 0.50 m scoring corridor. Full lines require a matched line with at least 90% overlap in both directions. Five of the six local human reviews are partial. Unmatched local drawings can remain unverified. The survey references cover all evaluated fold types.",
    ]
    parts.insert(
        parts.index("## Comparison against fixed references"),
        "![The native survey aerial with both candidate ridges and the final single ridge](survey-parallel-ridge.png)",
    )
    for k, title in (
        GROUPS
        | {
            "ch-pair-fresh": f"Final {new_count} unseen survey roofs",
            "new-survey": f"All {all_new} new survey roofs",
        }
    ).items():
        parts.extend([f"### {title}", table(scores[k])])
    old = scores["historic-survey"]["previous"]
    improved = scores["historic-survey"]["revised"]
    parts.append(
        f"The revised model remains a review version. On the 519 previously surveyed roofs it missed {improved['missed'] - old['missed']} additional marked folds, even as confirmed false lines fell by {old['confirmedFalse'] - improved['confirmedFalse']} and covered length increased by {improved['coveredM'] - old['coveredM']:.2f} m. The six local roofs also have {scores['human']['revised']['unverifiedDrawn']} drawings that the available human marks cannot classify."
    )
    parts.extend(
        [
            f"The first 70 survey roofs were scored before the endpoint check. The next 51 entered before duplicate removal was revised. A further 65 tested crest retention. The final {new_count} remained sealed until the side-selection model and policy were fixed. Each roof and original photograph occurs once in evaluation. The fresh roofs come from Swiss survey areas excluded from fitting and calibration. The four local roofs with only AI annotations are in their own cohorts in the score file. [Final scores](pair-check/scores.json) · [Results by roof](pair-check/per-roof.csv) · [Results by fold type](pair-check/by-type.json)",
            "## Remaining local misses",
            f"Of the original 29 outstanding long lines, {residual['revised']['missed']} still miss the one-to-one match. Their combined covered length increased from {residual['previous']['coveredM']:.2f} m to {residual['revised']['coveredM']:.2f} m out of {residual['revised']['markedM']:.2f} m. Each of the 16 originally discarded lines had matching geometry somewhere in the original optical pool. {sum(r['finalMatchingChoices'] > 0 for r in diag)} now have a proposal of the correct type among the allowed drawing changes. One is the recovered Greenville ridge. The 3.72 m Greenville valley still has no drawn match. The 12.93 m ridge at 29 Cambridge had four matching raw candidates and ranked 377th under the earlier length-weighted score. [All 16 candidate decisions](pair-check/discarded.json) · [Every human line](pair-check/long-lines.json)",
            "## Reproduce",
            "The original and revised graph controls, model weights, data partitions, per-roof scores and model recipes are frozen together. The top-level, endpoint-check and crest-check folders retain the earlier iterations. The pair-check folder contains the final results. To draw the Greenville roof from its source, run the following command from the repository root in the roof training environment.",
            "```sh\npython -m scripts.ml.training.rank_vicmap_crest_pairs predict 4fa078ff5ac6a8d4\n```",
        ]
    )
    (OUT / "README.md").write_text("\n\n".join(parts) + "\n")


def archive(survey_photo):
    ml = Path(__file__).resolve().parents[1]
    files = {
        p.relative_to(OUT).as_posix(): p
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    names = (
        "vicmap_rescue_roofs",
        "fit_vicmap_fold_rescue",
        "vicmap_rescue_surface",
        "draw_vicmap_fold_rescue",
        "vicmap_rescue_moves",
        "fit_vicmap_rescue_moves",
        "draw_vicmap_rescue_moves",
        "guard_vicmap_fold_endpoints",
        "evaluate_vicmap_fold_rescue",
        "fieldwork_vicmap_fold_rescue",
        "preserve_vicmap_crest",
        "rank_vicmap_crest_pairs",
        "report_vicmap_fold_rescue",
    )
    for name in names:
        files["recipe/" + name + ".py"] = ml / "training" / (name + ".py")
    files["recipe/vicmap_fold_rescue.py"] = ml / "vicmap_fold_rescue.py"
    files["recipe/test_vicmap_fold_rescue.py"] = ml / "tests/test_vicmap_fold_rescue.py"
    for uid in (fw.FOCUS, CAMBRIDGE, CAMBRIDGE29):
        files["vicmap/" + uid + ".png"] = corpus.WORK / "chips" / (uid + ".png")
    files["survey/" + SURVEY_PAIR + ".png"] = survey_photo
    manifest = dict(
        schema=1,
        series="vicmap-fold-rescue",
        parent=PARENT.name,
        parentManifest=fit.old.sha(PARENT / "manifest.json"),
        files={k: fit.old.sha(p) for k, p in files.items()},
    )
    uid = corpus.digest(encoded(manifest))[:16]
    manifest["run"] = uid
    dest = PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "archive"
            stage.mkdir()
            for key, p in files.items():
                output = stage / key
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, output)
            (stage / "manifest.json").write_bytes(encoded(manifest))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(manifest) or any(
        fit.old.sha(dest / name) != sha for name, sha in manifest["files"].items()
    ):
        raise ValueError("Immutable comparison differs from its manifest")
    corpus.save(OUT / "run.json", manifest)
    print("Verified native replays and comparison", uid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure", action="store_true")
    args = p.parse_args()
    figure()
    if not args.figure:
        report(verify(), discarded())
        archive(paired_figure())

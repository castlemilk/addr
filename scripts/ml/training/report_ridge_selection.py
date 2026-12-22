"""Publish the finite-ridge comparison, independent survey check and reproducible local model."""

import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import torch
from PIL import Image

from . import evaluate_ridge_selection as scoring
from . import learn_boundary_ridges as geometry

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

data, cases, old, OUT = scoring.data, scoring.cases, scoring.old, scoring.OUT


def review_miss(job):
    r, row, misses = job
    torch.set_num_threads(1)
    model = scoring.model
    shell = cases.prior.footprint(r["sourceEave"])
    item = dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])
    pack = model.choices(cases.image(r), shell, r["g"], r["sourceLines"], item)
    card, heads = model.weights()
    selected, acceptance = (
        model.select(pack, model.ratings(pack, heads), card["policy"])
        if pack is not None
        else ([], [])
    )
    result = []
    for m in misses:
        label = next(v for v in row["marks"] if v["mark"] == m["mark"])
        near, far = (np.asarray(label[k]) * r["g"] for k in ("near", "far"))
        matches = (
            [
                i
                for i, p in enumerate(pack.proposals)
                if geometry.distance(p.near, near)[0] and geometry.distance(p.far, far)[0]
            ]
            if pack is not None
            else []
        )
        best = max((float(acceptance[i]) for i in matches), default=None)
        passes_gate = any(
            acceptance[i]
            >= card["policy"]["gate"]
            + card["policy"].get("unanchoredOffset", 0) * (pack.x[i, 3] < 0.5 or pack.x[i, 4] < 0.5)
            for i in matches
        )
        if label["afterBothSides"]:
            reason = "connected on both roofs"
        elif label["after"] is not None:
            reason = "receiving roof matched only"
        elif not matches:
            reason = "no matching choice after deduplication"
        elif not passes_gate:
            reason = "crossing below drawing threshold"
        elif not set(matches).intersection(selected):
            reason = "finite endpoint rejected or another choice won"
        else:
            reason = "selected choice did not survive final matching"
        result.append(
            dict(
                source=r["source"],
                peer=r["peer"],
                mark=m["mark"],
                oldBestCorrectScore=m["bestEligibleScore"],
                matchingChoices=len(matches),
                bestCorrectAcceptance=best,
                outcome=reason,
            )
        )
    return result


def errors():
    records = data.records("previous")
    rows = old.read(OUT / "previous/per-pair.json")
    debt = old.read(data.PARENT / "fresh/remaining.json")
    tasks = []
    for r, row in zip(records, rows, strict=True):
        ms = [
            m
            for m in debt
            if m["source"] == r["source"] and m["peer"] == r["peer"] and m["bothSidesCandidate"]
        ]
        if ms:
            tasks.append((r, row, ms))
    with ProcessPoolExecutor(4) as pool:
        report = [v for result in pool.map(review_miss, tasks, chunksize=2) for v in result]
    if len(report) != 31:
        raise ValueError("Missing an original candidate selection check")
    old.corpus.save(OUT / "previous/candidate-decisions.json", report)


def line(ax, points, colour, style="-", width=2.4):
    p = np.asarray(points)
    h = ax.plot(p[:, 0], p[:, 1], style, color=colour, linewidth=width, solid_capstyle="round")[0]
    h.set_path_effects([patheffects.withStroke(linewidth=width + 1.1, foreground="#19292b")])


def layout(ax, img):
    ax.imshow(img, interpolation="nearest")
    ax.set_axis_off()


def examples():
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.2), facecolor="#f8f7f3", layout="constrained")
    examples = []
    for i, panel in enumerate(("previous", "fresh")):
        score = old.read(OUT / panel / "per-pair.json")
        draws = list(old.corpus.records(OUT / panel / "drawings.jsonl"))
        records = data.records(panel)
        # Show the largest reduction in erroneous length in the known cases and a typical
        # recovered line in the new cases. All other cases are available in the linked scores.
        if panel == "previous":
            pick = max(
                range(len(score)),
                key=lambda j: (
                    score[j]["before"]["unsupportedM"] - score[j]["after"]["unsupportedM"]
                ),
            )
        else:
            candidates = [
                j
                for j, v in enumerate(score)
                if v["before"]["misses"] > v["after"]["misses"] and v["after"]["false"] == 0
            ]
            if not candidates:
                candidates = [j for j, v in enumerate(score) if v["marks"]]
            pick = sorted(
                candidates,
                key=lambda j: score[j]["after"]["coveredM"] - score[j]["before"]["coveredM"],
            )[len(candidates) // 2]
        r, d, s = records[pick], draws[pick], score[pick]
        im = cases.image(r)
        names = ("Survey reference", "Earlier model", "Retrained model")
        for k, ax in enumerate(axes[i]):
            layout(ax, im)
            for roof in (r["sourceEave"], r["peerEave"]):
                line(ax, roof["ring"], "#f6cf75", ":", 0.9)
            if k == 0:
                for mark in s["marks"]:
                    line(ax, mark["near"], "#dcefeb", width=1.5)
                    line(ax, mark["far"], "#26e0c1", width=2.5)
                caption = f"{len(s['marks'])} surveyed crossing" + (
                    "" if len(s["marks"]) == 1 else "s"
                )
            else:
                arm = ("before", "after")[k - 1]
                for j, (q, own) in enumerate(
                    zip(d[arm]["lines"], d[arm]["ownedSource"], strict=True)
                ):
                    colour = "#ff835b" if j in s[arm]["falseIndices"] else "#26e0c1"
                    line(ax, own, "#dcefeb", width=1.5)
                    line(ax, q["points"], colour)
                caption = f"{s[arm]['coveredM']:.1f} m covered   ·   {s[arm]['unsupportedM']:.1f} m unsupported"
            if i == 0:
                ax.set_title(names[k], loc="left", fontsize=13, weight="bold")
            ax.text(0.0, -0.025, caption, transform=ax.transAxes, va="top", fontsize=9)
            if k == 0:
                name = "Previous test" if panel == "previous" else "Fresh test"
                ax.text(
                    0.02,
                    0.98,
                    name + "   " + r["source"][3:11],
                    transform=ax.transAxes,
                    va="top",
                    color="white",
                    fontsize=8.5,
                    bbox=dict(facecolor="#132925", alpha=0.86, edgecolor="none", pad=3),
                )
        examples.append(dict(panel=panel, source=r["source"], peer=r["peer"], tile=r["tile"]))
    fig.suptitle("Ridges across adjoining roofs", x=0.02, ha="left", weight="bold", fontsize=17)
    fig.supxlabel(
        "Gold dots outline each roof. Green shows the continuation on the receiving roof. Orange shows an unmatched join.",
        fontsize=9,
    )
    fig.savefig(
        OUT / "comparison.png",
        dpi=155,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.16,
    )
    plt.close(fig)
    old.corpus.save(OUT / "illustrated-cases.json", examples)


def flagged():
    check = old.read(OUT / "flagged-join.json")
    score = old.read(OUT / "flagged/per-pair.json")[0]
    drawing = next(iter(old.corpus.records(OUT / "flagged/drawings.jsonl")))
    target = np.asarray(check["fits"]["peer"]["nativePoints"])
    result = {}
    for arm in ("before", "after"):
        possibilities = [np.asarray(q["points"]) for q in drawing[arm]["lines"]]
        endpoint_errors = [
            min(
                (np.linalg.norm(p - o, axis=1) * 0.1 for o in (target, target[::-1])), key=max
            ).tolist()
            for p in possibilities
        ]
        best = min(endpoint_errors, key=max, default=[])
        result[arm] = dict(
            lines=len(possibilities), officialFalse=score[arm]["false"], endpointErrorsToPlaneM=best
        )
    old.corpus.save(OUT / "flagged/model-vs-planes.json", result)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), facecolor="#f8f7f3", layout="constrained")
    for j, (ax, name, title) in enumerate(
        zip(
            axes,
            ("second", "primary", "primary"),
            ("2019 aerial", "2022 aerial", "Surveyed plane intersections"),
            strict=True,
        )
    ):
        with Image.open(OUT / ("flagged-join-" + name + ".png")) as img:
            layout(ax, np.asarray(img))
        if j == 2:
            line(ax, check["fits"]["source"]["nativePoints"], "#dcefeb", width=2.0)
            line(ax, target, "#26e0c1")
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
    fig.supxlabel(
        f"The adjoining ridge measures {check['fits']['peer']['independentLengthM']:.2f} m. The two crests meet within {1000 * check['independentSeamGapM']:.0f} mm in plan.",
        fontsize=9,
    )
    fig.savefig(OUT / "flagged-join-review.png", dpi=145, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return result


def new_false_joins():
    rows = old.read(OUT / "fresh/per-pair.json")
    draws = list(old.corpus.records(OUT / "fresh/drawings.jsonl"))
    roofs = data.records("fresh")
    extra = []
    for r, d, s in zip(roofs, draws, rows, strict=True):
        if s["after"]["false"] <= s["before"]["false"]:
            continue
        for j in s["after"]["falseIndices"]:
            p = np.asarray(d["after"]["lines"][j]["points"]) * r["g"]
            entry = dict(
                source=r["source"],
                peer=r["peer"],
                metresPerPixel=r["g"],
                points=(p / r["g"]).tolist(),
                predictedLengthM=float(np.linalg.norm(p[1] - p[0])),
            )
            if s["marks"]:
                org, tip = min(
                    (np.asarray(m["far"]) * r["g"] for m in s["marks"]),
                    key=lambda t: np.linalg.norm(p - t, axis=1).sum(),
                )
                u = tip - org
                length = float(np.linalg.norm(u))
                u /= length
                offset = (p - org) @ [-u[1], u[0]]
                entry.update(
                    surveyLengthM=length,
                    signedOffsetsM=offset.tolist(),
                    shortByM=float(length - (p[1] - org) @ u),
                    surveyPoints=(np.stack([org, tip]) / r["g"]).tolist(),
                )
                if not extra:
                    im = cases.image(r)
                    fig, axes = plt.subplots(
                        1, 2, figsize=(8.2, 3.8), facecolor="#f8f7f3", layout="constrained"
                    )
                    for ax in axes:
                        layout(ax, im)
                    axes[0].set_title("Original aerial", loc="left", fontsize=12, weight="bold")
                    axes[1].set_title(
                        "Receiving roof, enlarged", loc="left", fontsize=12, weight="bold"
                    )
                    line(axes[1], entry["surveyPoints"], "#26e0c1", width=2.0)
                    line(axes[1], entry["points"], "#ff835b", width=2.0)
                    xy = np.concatenate([entry["surveyPoints"], entry["points"]])
                    lo = xy.min(0) - 28
                    hi = xy.max(0) + 28
                    axes[1].set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
                    fig.supxlabel(
                        "Green shows the surveyed crest. Orange shows the newly drawn line.",
                        fontsize=10,
                    )
                    fig.savefig(
                        OUT / "fresh/new-false-join.png",
                        dpi=145,
                        bbox_inches="tight",
                        pad_inches=0.15,
                    )
                    plt.close(fig)
            extra.append(entry)
    old.corpus.save(OUT / "fresh/new-false-joins.json", extra)
    return extra


def report():
    errors()
    examples()
    review = flagged()
    extra = new_false_joins()
    previous = old.read(OUT / "previous/scores.json")
    fresh = old.read(OUT / "fresh/scores.json")
    card = old.read(OUT / "selection.json")
    flagged_case = old.read(OUT / "flagged-join.json")
    older = old.read(data.PARENT / "fresh/scores.json")["totals"]["before"]["unsupportedM"]
    old_extra = previous["totals"]["before"]["unsupportedM"] - older
    field = old.read(OUT / "field.json")
    strip = old.read(OUT / "strips.json")
    debt = old.read(OUT / "previous/unsupported.json")
    old_false = next(q for q in debt if q["source"].startswith("ID_627E6E6F"))
    text = [
        "# Selecting the ridge that crosses a shared roof boundary",
        f"The earlier model had a candidate matching both roofs on 31 of its 35 misses. Thirty fell below its drawing threshold. The other lost to a parallel candidate. The retrained selector recovered {previous['focusRecovered']} of those 31 on the receiving roof, with {previous['focusRecoveredAndConnected']} also matching and connecting on the source roof. Across the full previous set it gained {len(previous['regained'])} marked continuations and lost {len(previous['lost'])} earlier matches. [The 31 candidate decisions](previous/candidate-decisions.json)",
        "| Set | Model | Misses | False joins | Surveyed length covered | Unsupported length | Both sides matched | At least 90% covered |\n|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rec in (("Previous test", previous), ("Fresh test", fresh)):
        for arm in ("before", "after"):
            v = rec["totals"][arm]
            text[-1] += (
                f"\n| {name}, {rec['pairs']} pairs | {arm.title()} | {v['misses']}/{v['eligible']} | {v['false']} | {v['coveredM']:.2f} / {v['markedM']:.2f} m ({v['coveredM'] / v['markedM']:.1%}) | {v['unsupportedM']:.2f} m | {v['bothSidesMatched']} | {v['full']} |"
            )
    text.extend(
        [
            "![Earlier and retrained ridge drawings](comparison.png)",
            f"The earlier model had added {old_extra:.2f} m of unsupported ridge compared with its own predecessor. Its worst parallel choice on roof 627E6E6F contributed {old_false['beforeM']:.2f} m. The same roof now contributes {old_false['afterM']:.2f} m. [Unsupported length for every affected pair](previous/unsupported.json)",
            f"The image models trained on {field['pairs']} adjoining pairs. One reads the full roof shape. The other examined {strip['candidates']:,} narrow image strips aligned along proposed crests, including competing parallel lines and early or overlong ends. The separate selector trained on {card['trainPairs']} further pairs and {card['trainingChoices']:,} candidate drawings in both directions. It weighs the shoulders on each side of the ridge, its finite endpoints and evidence from each building. The drawing thresholds were selected on {card['developmentPairs']} other validation pairs, subject to retaining the known chimney continuation and rejecting the known flat step. The fresh aerials were scored afterward. [Training record](selection.json)",
            f"The fresh test contains {fresh['buildings']} previously unused buildings in {fresh['cells']} Swiss map tiles reserved for testing. Each native RGB chip was verified against its source aerial, with disjoint building IDs, photographs and fitting tiles. Both models used the same exterior footprints and independent upstream roof drawings. Their predictions were saved before the survey references were scored. The length and miss measures apply to the receiving roof. The two-sided count additionally requires the source line to match and connect within 0.65 m. [Fresh per-pair comparison](fresh/per-pair.json) · [Earlier per-pair comparison](previous/per-pair.json)",
            "## Flagged St Gallen join",
            f"The 2019 and 2022 aerials show the same crest. Independent intersections of the survey planes measure {flagged_case['fits']['source']['independentLengthM']:.2f} m on the source roof and {flagged_case['fits']['peer']['independentLengthM']:.2f} m on the receiving roof. At the building boundary their horizontal separation is {1000 * flagged_case['independentSeamGapM']:.0f} mm and their heights agree. The shared-edge reference omitted the receiving ridge because a {100 * flagged_case['fits']['peer']['sliverAltitudesM'][0]:.1f} cm-wide survey triangle falls below its 8 cm threshold. The frozen reference still counts every join drawn here as false. Before, the model drew {review['before']['lines']} crossing. After, it drew {review['after']['lines']}. [Frozen reference and endpoint errors](flagged/model-vs-planes.json) · [Independent plane measurements and original sources](flagged-join.json)",
            "![Two original flights and the independent surveyed crest](flagged-join-review.png)",
            "The local predictor accepts `--selected-boundary-ridges` to reproduce this model and `--boundary-ridges` for the earlier version. Both require adjoining exterior footprints on the same photograph. These measurements apply to cross-boundary ridges on Swiss aerials. [Fresh survey scores](fresh/scores.json) · [Previously skipped candidates](previous/scores.json)",
        ]
    )
    if extra and "surveyLengthM" in extra[0]:
        x = extra[0]
        text.append(
            f"The additional false join on fresh roof {x['source'][3:11]} follows a real crest in parallel. Its {x['predictedLengthM']:.2f} m line lies {np.mean(np.abs(x['signedOffsetsM'])):.2f} m to the side of the surveyed {x['surveyLengthM']:.2f} m ridge and stops {x['shortByM']:.2f} m early. The scoring tolerance is 0.50 m. This remains a miss and a false join. [Original aerial and enlarged comparison](fresh/new-false-join.png) · [Endpoint measurements](fresh/new-false-joins.json)"
        )
    (OUT / "README.md").write_text("\n\n".join(text) + "\n")


def archive():
    files = {
        str(p.relative_to(OUT)): p for p in OUT.rglob("*") if p.is_file() and p.name != "run.json"
    }
    root = Path(scoring.model.__file__).parent
    for name in (
        "predict_natural_crest",
        "ridge_choice_field",
        "ridge_pair_strips",
        "ridge_selection",
        "training/ridge_selection_roofs",
        "training/learn_ridge_choice_field",
        "training/learn_ridge_pair_strips",
        "training/learn_ridge_selection",
        "training/review_ridge_join",
        "training/evaluate_ridge_selection",
        "training/report_ridge_selection",
        "tests/test_vicmap_ridge_selection",
    ):
        files["recipe/" + name + ".py"] = root / (name + ".py")
    manifest = dict(
        schema=1,
        series="physical-ridge-continuation",
        parent=data.PARENT.name,
        parentManifest=data.sha(data.PARENT / "manifest.json"),
        files={k: data.sha(p) for k, p in files.items()},
    )

    def encode(value):
        return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()

    key = hashlib.sha256(encode(manifest)).hexdigest()[:16]
    target = data.PARENT.parent / key
    manifest["run"] = key
    if not target.exists():
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "snapshot"
            for name, p in files.items():
                dest = staged / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(p, dest)
            (staged / "manifest.json").write_bytes(encode(manifest))
            if not target.exists():
                staged.rename(target)
    if (target / "manifest.json").read_bytes() != encode(manifest) or any(
        data.sha(target / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Archived ridge selection changed")
    old.corpus.save(
        OUT / "run.json",
        dict(
            id=key,
            parent=data.PARENT.name,
            manifest=str(target / "manifest.json"),
            status="local-evaluation",
        ),
    )
    print("Verified local run", key, flush=True)


if __name__ == "__main__":
    report()
    archive()

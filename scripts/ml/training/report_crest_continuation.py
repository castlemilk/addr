"""Publish the original chimney photo, the before/after drawing and the frozen comparison."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

from . import evaluate_crest_continuation as test

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Circle

old, OUT, WORK = test.old, test.OUT, test.WORK


def comparison():
    photo = Image.open(OUT / "chimney-native.png").convert("RGB")
    current = old.read(OUT / "chimney-drawing.json")
    previous = old.read(WORK / "chimney-before.json")
    record = old.read(OUT / "chimney-check.json")
    far = current["adjoiningRidges"][0]
    source_slot = far["incomingSlot"]
    arrived = np.array(current["lines"][source_slot]["points"])
    candidates = [
        np.array(q["points"])
        for q in previous["lines"]
        if q["kind"] == "ridge" and len(q["points"]) == 2
    ]
    before = min(
        candidates,
        key=lambda p: min(np.linalg.norm(p - arrived), np.linalg.norm(p[::-1] - arrived)),
    )
    beyond = np.array(far["points"])
    flag = old.read(OUT / "chimney-input.json")["confirmedObstructions"][0]
    fig, axs = plt.subplots(1, 3, figsize=(7.9, 5.65), facecolor="#f8f6ef")
    fig.subplots_adjust(left=0.035, right=0.98, bottom=0.09, top=0.82, wspace=0.04)
    fig.text(
        0.041,
        0.96,
        "The ridge continues beyond the chimney",
        fontsize=17,
        weight="bold",
        color="#18322b",
        va="top",
    )
    fig.text(
        0.042,
        0.898,
        "Original 10 cm aerial  •  Same crop in all three panels",
        fontsize=9,
        color="#3b534b",
    )
    for ax, title in zip(axs, ("Original aerial", "Previous model", "New model"), strict=True):
        ax.imshow(photo, interpolation="nearest")
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=11, color="#18322b", pad=6)
    axs[0].add_patch(Circle(flag["point"], 12, edgecolor="#ffcb5c", linewidth=1.35, fill=False))

    def stroke(ax, points, color):
        (line,) = ax.plot(
            points[:, 0], points[:, 1], color=color, linewidth=1.6, solid_capstyle="round", zorder=4
        )
        line.set_path_effects(
            [
                patheffects.Stroke(linewidth=2.8, foreground="#253930", alpha=0.85),
                patheffects.Normal(),
            ]
        )

    stroke(axs[1], before, "#6be6ee")
    stroke(axs[2], arrived, "#6be6ee")
    stroke(axs[2], beyond, "#ffcc58")
    axs[1].scatter(
        *before[np.argmin(np.linalg.norm(before - beyond[0], axis=1))],
        s=21,
        c="#6be6ee",
        edgecolors="#263b34",
        linewidths=1,
        zorder=5,
    )
    axs[2].scatter(*beyond[-1], s=21, c="#ffcc58", edgecolors="#263b34", linewidths=1, zorder=5)
    fig.text(
        0.045,
        0.035,
        f"Gold shows the additional {record['farSide'][0]['drawnM']:.2f} m to the far eave.",
        fontsize=10,
        color="#293f37",
    )
    fig.savefig(OUT / "chimney-comparison.png", dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


def audit_debt():
    previous = list(csv.DictReader((test.data.data.OUT / "blind/per-roof.csv").open()))
    earlier = {
        b["id"]: (float(b["unsupportedRidgeM"]), float(a["unsupportedRidgeM"]))
        for b, a in zip(previous[::2], previous[1::2], strict=True)
    }
    current = list(csv.DictReader((OUT / "audit/per-roof.csv").open()))
    rec = original = 0.0
    detail = []
    for b, a in zip(current[::2], current[1::2], strict=True):
        before = float(b["unsupportedRidgeM"])
        after = float(a["unsupportedRidgeM"])
        start, old_ = earlier[b["id"]]
        if not np.isclose(before, old_):
            raise ValueError("Mismatched prior unsupported length")
        debt = max(0.0, old_ - start)
        rec_here = min(debt, max(0.0, old_ - after))
        original += debt
        rec += rec_here
        if debt or abs(after - before) > 0.001:
            detail.append(
                dict(
                    id=a["id"],
                    earlierM=start,
                    previousM=before,
                    newM=after,
                    priorExcessRemovedM=rec_here,
                )
            )
    return dict(
        earlierTotalM=sum(v[0] for v in earlier.values()),
        originalPositiveDebtM=original,
        priorExcessRemovedOnSameRoofsM=rec,
        priorExcessStillPresentM=original - rec,
        perRoof=detail,
    )


def publish():
    for panel in ("fresh", "audit", "cases"):
        if old.read(OUT / panel / "seal.json") != test.signature(panel):
            raise ValueError("Changed drawings for " + panel)
    if (
        test.sha(OUT / "fresh-context.jsonl")
        != old.read(OUT / "fresh-context-check.json")["drawings"]
    ):
        raise ValueError("Changed adjoining checks")
    case = old.read(OUT / "chimney-check.json")
    joined = old.read(OUT / "fresh-context-check.json")
    score = {k: old.read(OUT / k / "scores.json") for k in ("fresh", "audit", "cases")}
    d = audit_debt()
    old.corpus.save(OUT / "unsupported-audit.json", d)
    flags = old.read(OUT / "nine-endpoints.json")
    unique = {(q["id"], q["mark"], q["markEnd"]): q["oneToOne"] for q in flags}
    flags_after = sum(q["afterM"] <= 0.5 for q in flags)
    flags_before = sum(q["beforeM"] <= 0.5 for q in flags)
    physical = {
        k: sum(v[k] is not None and v[k] <= 0.5 for v in unique.values())
        for k in ("before", "after")
    }
    s = case["farSide"][0]
    n = joined["eligibleContinuations"]
    pairs = old.read(OUT / "adjacent-pairs.json")
    lines = [
        "# Ridge continuation through a chimney",
        f"The earlier drawing ended at the shared outline. The new model traces each adjoining roof in its own native image window. It joins the two predictions when their bearing and finite endpoints agree and the roof cap is visible on the far side. For this roof, the added segment measures {s['drawnM']:.2f} m and its far endpoint is {s['endpointErrorsM'][1]:.2f} m from the independent survey. The replay file contains no chimney marker.",
        "![Native aerial and roof drawings](chimney-comparison.png)",
        "## Frozen model comparisons",
        "Misses and false lines cover ridges, hips and valleys. Covered length counts the part of reference lines reached by a drawing. Each pair of results uses the same imagery and roof outlines.",
        "| Evaluation | Misses | False lines | Covered length | Unsupported ridge |\n|---|---:|---:|---:|---:|",
    ]

    def form(metrics, key, format_):
        return f"{metrics['before'][key]:{format_}} → {metrics['after'][key]:{format_}}"

    for panel, group, name in (
        ("fresh", "fresh", "119 fresh Swiss roofs"),
        ("audit", "blind", "377 previously reviewed Swiss roofs"),
        ("cases", "mooroolbark", "6 Mooroolbark human edits"),
    ):
        m = score[panel]["metrics"][group]
        unsupported = (
            (form(m, "unsupportedRidgeM", ",.2f") + " m") if panel != "cases" else "Partial labels"
        )
        lines[-1] += (
            f"\n| {name} | {form(m, 'missed', ',d')} | {form(m, 'confirmedFalse', ',d')} | {form(m, 'coveredM', ',.2f')} m | {unsupported} |"
        )
    f = score["fresh"]["metrics"]["fresh"]
    a = score["audit"]["metrics"]["blind"]
    row = f"The fresh roof sample had {f['before']['missedRidges']} → {f['after']['missedRidges']} missed ridges and {f['before']['falseRidges']} → {f['after']['falseRidges']} false ridges. Among its {f['after']['pairedTips']} comparable endpoints, {f['after']['overshootCount']} exceeded the survey by more than 0.50 m in each version and {score['fresh']['newOvershoots']} newly crossed that tolerance. Repeated scoring used the source-window RGB bytes. All {score['fresh']['nativePhotosChecked']} eligible photos received a drawing."
    lines.extend(
        [
            row,
            "## The nine skipped endpoints",
            f"The nine flagged strokes improved from {flags_before} to {flags_after} ends within 0.50 m. They represent {len(unique)} distinct survey endpoints. Independent one-to-one matching improved from {physical['before']} to {physical['after']} of those {len(unique)} endpoints. One newly selected end is shared with two overlapping source fragments on 2434E15C. The original 7D23CF90 stroke stays short while the drawing of that physical crest reaches the surveyed stop. [Individual decisions](nine-endpoints.json)",
            f"Across the 377-roof audit, unsupported ridge fell by {a['before']['unsupportedRidgeM'] - a['after']['unsupportedRidgeM']:.2f} m. The model before the last revision had {d['earlierTotalM']:,.2f} m. Of the {d['originalPositiveDebtM']:.2f} m introduced on individual roofs in the last revision, {d['priorExcessRemovedOnSameRoofsM']:.2f} m was recovered on those same roofs. {d['priorExcessStillPresentM']:.2f} m persists there. Removing false overlapping strokes elsewhere accounts for the rest of the net benefit. [Per-roof audit](unsupported-audit.json)",
            "## Crossings between roof outlines",
            f"{joined['roofsWithAdjoiningOutlines']} fresh roofs touched another mapped roof. The survey showed {n} nearly straight continuations across their shared boundaries. The previous single-outline output displayed none of the adjoining sections. The new pass drew {joined['emitted']} connections, matched {n - joined['missed']}, missed {joined['missed']} and made {joined['false']} false connection. It covered {joined['coveredM']:.2f} of {joined['markedM']:.2f} surveyed metres. These measurements concern the additional linked portions and sit outside the per-roof totals above. An adjoining roof can also have a valid ridge in its own separate drawing. [Cross-boundary scores](fresh-context-check.json)",
            "## Training and replay",
            f"The endpoint decisions used 1,103 separate training roofs and 468 development roofs. The adjoining-roof classifier also trained on {pairs['trainPairs']} actual roof pairs and used {pairs['devPairs']} geographically separate pairs to choose its thresholds. Perturbations during training changed candidate geometry. All test photographs use unaltered camera pixels. The six local human edits and the chimney were excluded from fitting. The ridge predictor exposes the new option as `--crest-continuation`.",
            "The chimney geometry, independently detected peer lines and native image can be replayed directly. The prediction file includes the owning roof and the matching peer stroke for the extra segment. [Blind input](chimney-blind-input.json) · [Native photo](chimney-native.png) · [Automatic output](chimney-drawing.json) · [Survey comparison](chimney-check.json)",
        ]
    )
    (OUT / "README.md").write_text("\n\n".join(lines) + "\n")
    old.corpus.save(OUT / "chimney-before.json", old.read(WORK / "chimney-before.json"))
    files = {
        str(p.relative_to(OUT)): test.sha(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.name != "run.json"
    }
    ml = Path(test.model.__file__).parent
    names = (
        "ridge_continuation",
        "ridge_joint_crest",
        "ridge_crest_ownership",
        "ridge_extension_support",
        "ridge_adjoining_roof",
        "predict_natural_crest",
        "training/crest_continuation_roofs",
        "training/evaluate_crest_continuation",
        "training/crest_context_evaluation",
        "training/independent_adjoining_roofs",
        "training/learn_crest_continuation",
        "training/learn_adjoining_crest",
        "training/learn_adjoining_pairs",
        "training/learn_crest_ownership",
        "training/learn_extension_support",
        "training/learn_joint_crest",
        "training/report_crest_continuation",
        "tests/test_vicmap_crest_continuation",
    )
    paths = {k: OUT / k for k in files}
    paths.update({"recipe/" + n + ".py": ml / (n + ".py") for n in names})
    paths["source-drawings/fresh.jsonl"] = WORK / "fresh-baseline.jsonl"
    parent = test.data.data.PARENT.parent / "5c77eeb67e89a9b7"
    manifest = dict(
        schema=1,
        series="physical-ridge-continuation",
        parent=parent.name,
        parentManifest=test.sha(parent / "manifest.json"),
        files={k: test.sha(p) for k, p in paths.items()},
    )

    def encode(v):
        return (json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode()

    key = hashlib.sha256(encode(manifest)).hexdigest()[:16]
    manifest["run"] = key
    dest = parent.parent / key
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "snapshot"
            stage.mkdir()
            for k, source in paths.items():
                target = stage / k
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            (stage / "manifest.json").write_bytes(encode(manifest))
            if not dest.exists():
                stage.rename(dest)
    if (dest / "manifest.json").read_bytes() != encode(manifest) or any(
        test.sha(dest / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Versioned run differs from the sealed output")
    old.corpus.save(
        OUT / "run.json",
        dict(
            id=key,
            parent=parent.name,
            manifest=str(dest / "manifest.json"),
            freshDrawings=test.sha(OUT / "fresh/drawings.jsonl"),
            status="local-evaluation",
        ),
    )
    print("Verified release", key, flush=True)


if __name__ == "__main__":
    comparison()
    publish()

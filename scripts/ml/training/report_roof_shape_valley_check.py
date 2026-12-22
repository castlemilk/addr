"""Compare frozen roof drawings on three survey areas and partial local human edits."""

import json
from collections import Counter

from ..scene_training import atomic_json
from . import evaluate_roof_shape_valley_check as run
from . import report_roof_shapes as pictures
from .prepare_parallel_folds import saved
from .report_roof_junction_completion import aggregate

OUT = run.OUT
MEASURED = (run.parent.MEASURED, run.trial.MEASURED, run.MEASURED)
AERIAL = (run.parent.AERIAL, run.trial.AERIAL, run.AERIAL)
FRESH, REPLAY = "Third survey area", "First two survey areas"


def summary(rows):
    return {
        "roofs": len(rows),
        "valleyChecks": dict(Counter(r["valleyCheck"] for r in rows if r["valleyCheck"])),
        **{model: aggregate(rows, model) for model in (*AERIAL, *MEASURED)},
    }


def change(values, versions, kind, metric):
    values = [values[v][kind][metric] for v in versions]
    return " → ".join(f"{x:,.2f}" if metric.endswith("M") else f"{x:,}" for x in values)


def line(label, values, versions, kind="all"):
    cells = [
        change(values, versions, kind, metric) for metric in ("missed", "false", "full", "coveredM")
    ]
    denominator = values[versions[-1]][kind]["markedM"]
    return f"| {label} | {values['roofs']} | " + " | ".join(cells) + f" | {denominator:,.2f} |"


HEADER = [
    "| Roofs | Count | Misses | False positives | Full lines | Length covered (m) | Marked length (m) |",
    "|---|---:|---:|---:|---:|---:|---:|",
]


def main():
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if seal["drawings"] != run.model.DIGEST(OUT / "drawings.json.gz") or any(
        seal[k] != h for k, h in run.signature().items()
    ):
        raise ValueError("Unsigned input to report")
    scores = saved(OUT / "scores.json.gz")
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    if len(scores) != len(drawings) or set(drawings) != {r["id"] for r in scores}:
        raise ValueError("Different scoring and drawing rosters")
    fresh = [r for r in scores if r["panel"] == run.roster.AREA]
    replay = [r for r in scores if r["panel"] in run.trial.roster.SHEETS]
    rows = {
        FRESH: fresh,
        REPLAY: replay,
        "Earlier surveys": [
            r
            for r in scores
            if r["panel"] not in ("human", run.roster.AREA, *run.trial.roster.SHEETS)
        ],
        "Mooroolbark human edits": [r for r in scores if r["panel"] == "human"],
        "24 Cambridge Road": [r for r in scores if r["id"] == run.trial.trial.v45.TARGET],
    }
    if len(fresh) != seal["fresh"] or any(not r["complete"] for r in fresh + replay):
        raise ValueError("Incomplete fresh survey")
    result = {k: summary(v) for k, v in rows.items()}
    shape = {
        group: {k: summary([r for r in subset if r["group"] == k]) for k in pictures.GROUPS}
        for group, subset in ((FRESH, fresh), (REPLAY, replay))
    }
    with run.roster.register():
        examples = pictures.figures(
            fresh,
            drawings,
            versions=(MEASURED[0], MEASURED[-1]),
            out=OUT,
            title="Roof shapes on the third survey area",
            model_label="v47.1 and laser",
        )
    atomic_json(
        OUT / "comparison.json", dict(groups=result, bySurveyShape=shape, examples=examples)
    )
    text = [
        "# Measured roof shapes and valley checks",
        "",
        "Each three-way comparison runs from v46.1 to v47 to v47.1. The models use the same footprint, aerial and, where indicated, laser surface. The earlier model is available for direct comparison in Scenes.",
        "",
        "## Lines across survey areas",
        "",
        *HEADER,
    ]
    for group, measurements in result.items():
        for versions, caption in ((AERIAL, "aerial"), (MEASURED, "aerial and laser")):
            if versions is MEASURED and group in ("Mooroolbark human edits", "24 Cambridge Road"):
                continue
            text.append(line(f"{group}, {caption}", measurements, versions))
    text += ["", "## Valleys only", "", *HEADER]
    for group, measurements in result.items():
        local = group in ("Mooroolbark human edits", "24 Cambridge Road")
        text.append(line(group, measurements, AERIAL if local else MEASURED, kind="valley"))
    text += [
        "",
        "## Apexes and faces",
        "",
        "| Survey area | Matched apexes | Marked apexes | Matched faces | Marked faces |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, measurements in result.items():
        versions = AERIAL if group in ("Mooroolbark human edits", "24 Cambridge Road") else MEASURED
        last = measurements[versions[-1]]
        text.append(
            f"| {group} | {change(measurements, versions, 'apex', 'matched')} | {last['apex']['marked']} | "
            f"{change(measurements, versions, 'faces', 'matched')} | {last['faces']['marked']} |"
        )
    for group, families in shape.items():
        text += [
            "",
            f"## {group} by surveyed shape",
            "",
            "These rows count all folds on roofs of the named shape. All three models receive the aerial and laser surface.",
            "",
            *HEADER,
        ]
        text.extend(
            line(family, measurements, MEASURED) for family, measurements in families.items()
        )
    cfg = json.loads((OUT / "training.json").read_bytes())
    text += [
        "",
        "## Comparing drawings",
        "",
        "Each row shows the original aerial, the earlier model, the valley-checked model and the surveyed creases. The examples include the median length gain among improving roofs in each illustrated group and the largest increase in false lines on an individual roof.",
        "",
        "![Drawings on the final survey area](fresh-roof-shapes.jpg)",
        "",
        "## What the comparisons support",
        "",
        "Measured heights improved single ridges and hipped roofs across all three survey areas. On the third area the two new models drew the same lines. Eight roofs there had at least three valleys. Their false lines fell, but full lines fell from four to three and 84 marked lines were still missed. There was one hips-only roof. Its recovered hip came with four false lines.",
        "",
        "The extra valley check increased valley length covered on the first two areas and the earlier surveys. On the first two areas it also added seven false lines overall compared with v47. The third area supplied no independent examples where the extra check changed a drawing. Keep v47.1 as a comparison option.",
        "",
        "The six local drawings use aerial imagery alone. Both new aerial selectors retained the earlier model during calibration. At 24 Cambridge the model still misses three marked ridge spans, one hip and one valley. The previously corrected right-hand valley reaches within 0.11 m of the human endpoint.",
        "",
        "The public elevation catalogue returned terrain or coarse surface products for the Mooroolbark search area. It did not return a downloadable roof-height point cloud. [Catalogue response](mooroolbark-elevation.json) · [Geoscience Australia ELVIS](https://www.ga.gov.au/scientific-topics/national-location-information/elvis-elevation-information-system)",
        "",
        "## Training and measurement",
        "",
        f"The valley check learned from {cfg['examples']:,} labelled line examples on {len(cfg['trainingIds'])} training roofs and selected its operating point on {len(cfg['calibrationIds'])} other roofs. The first two survey areas were fresh for v47 and were replayed for v47.1. The third area, Swiss sheet 1168-42, was reserved before fitting the valley check. All 79 roofs from its reserved footprint sample were drawn from imagery and surface measurements before the survey folds were opened.",
        "",
        "A line match requires the existing one-to-one angle, distance and overlap checks. Length counts marked metres within 0.5 m of a prediction with the correct role. Full lines need at least 90% mutual overlap. Mooroolbark edits are partial and only a directly conflicting label counts as a local false positive.",
        "",
        "The model compares a gable, one or two hip ends, a pyramid and intersecting wings. Its raised and recessed joins come from adjacent fitted roof planes. The valley check samples both sides along a changed channel at four distances, retains a supported earlier channel and flags weak new ones for review.",
        "",
        "[Geometry and aerial models](../README.md) · [All measurements](comparison.json) · [Per-roof scores](scores.json.gz) · [Drawing seal](drawing-seal.json) · [Valley training](training.json) · [Survey source](source.json) · [Laser sources](height-sources.json)",
    ]
    (OUT / "README.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()

"""Publish paired results by surveyed fold pattern and render fresh-roof examples."""

import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_roof_shapes as benchmark
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_junction_completion import COLORS, aggregate
from .report_roof_structure import font

OUT = benchmark.OUT
VERSIONS = benchmark.VERSIONS
GROUPS = (
    "No marked folds",
    "One ridge only",
    "Multiple ridges only",
    "Hips without a ridge",
    "Hips and a ridge",
    "One or two valleys",
    "Three or more valleys",
)
LIVE = "http://127.0.0.1:3008/scenes?scene=house-30296&status=all&frame=all&lots=all&object=0ead4a2d63f58042&layer=model&valleys=roofshapes"


def summarize(rows):
    out = {"roofs": len(rows)}
    for a, b in zip(VERSIONS[::2], VERSIONS[1::2], strict=True):
        for v in (a, b):
            out[v] = aggregate(rows, v)
        changes = [r for r in rows if r["chosen"][b]]

        def delta(row, before=a, after=b):
            return sum(row[after][c]["missed"] - row[before][c]["missed"] for c in COLORS)

        out[b].update(
            changes=len(changes),
            fewerMisses=sum(delta(r) < 0 for r in changes),
            moreMisses=sum(delta(r) > 0 for r in changes),
            selected=dict(Counter(r["chosen"][b] for r in changes)),
        )
    return out


def figures(
    rows,
    drawings,
    *,
    versions=VERSIONS[2:],
    out=OUT,
    title="Roof shapes on the two fresh survey areas",
    model_label="v47 and laser",
):
    before, after = versions

    def total(r, v, metric):
        return sum(r[v][kind][metric] for kind in COLORS)

    def delta(r, k):
        return total(r, after, k) - total(r, before, k)

    selected = []
    for name in ("One ridge only", "Hips and a ridge", "Three or more valleys"):
        options = [
            r
            for r in rows
            if r["group"] == name
            and delta(r, "missed") < 0
            and delta(r, "false") <= 0
            and delta(r, "coveredM") > 0
        ]
        options.sort(key=lambda r: (delta(r, "coveredM"), r["id"]))
        if options:
            selected.append((options[len(options) // 2], name))
    regress = [
        r for r in rows if r["id"] not in {s["id"] for s, _ in selected} and delta(r, "false") > 0
    ]
    if regress:
        selected.append(
            (
                max(regress, key=lambda r: (delta(r, "false"), -delta(r, "coveredM"), r["id"])),
                "Largest increase in false lines",
            )
        )
    if not selected:
        return []
    w, h, gap = 270, 199, 12
    paper = Image.new("RGB", (4 * w + 5 * gap, 119 + len(selected) * (h + 60) + 26), "#f7f5ef")
    pen = ImageDraw.Draw(paper)
    ink = "#21332d"
    pen.text((gap, 8), title, font=font(23, True), fill=ink)
    for j, (k, c) in enumerate(COLORS.items()):
        x = gap + j * 100
        pen.line((x, 48, x + 22, 48), fill="#23352d", width=6)
        pen.line((x, 48, x + 22, 48), fill=c, width=3)
        pen.text((x + 28, 38), k.capitalize(), font=font(14), fill=ink)
    for i, label in enumerate(
        ("Original aerial", "v46.1 and laser", model_label, "Survey reference")
    ):
        pen.text((gap + i * (w + gap), 63), label, font=font(16, True), fill=ink)
    reader = benchmark.trial.reference.references
    examples = []
    for index, (r, label) in enumerate(selected):
        y = 112 + index * (h + 60)
        pen.text(
            (gap, y - 22),
            label + "   ·   " + r["id"].removeprefix("ID_").split("-")[0],
            font=font(15, True),
            fill=ink,
        )
        gr = drawings[r["id"]]
        with benchmark.roster.area(r["panel"]) as key:
            for uid, im, roof, g, ref, complete, _ in reader(key, r["tile"]):
                if uid != r["id"]:
                    continue
                if not complete:
                    raise ValueError("Fresh illustration needs a complete survey")
                bounds = np.array(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.0 / g
                src, origin, step = crop(im, bounds, (w, h))
                for j, version in enumerate((None, before, after, "reference")):
                    pic = src.copy()
                    brush = ImageDraw.Draw(pic)
                    if version:
                        for kind, color in COLORS.items():
                            paths = (
                                ref[kind]
                                if version == "reference"
                                else [
                                    q["points"] for q in gr[version]["lines"] if q["kind"] == kind
                                ]
                            )
                            for path in paths:
                                pixels = [tuple(p) for p in (np.asarray(path) - origin) / step]
                                brush.line(pixels, fill="#20342c", width=4)
                                brush.line(pixels, fill=color, width=2)
                    paper.paste(pic, (gap + j * (w + gap), y))
                break
            else:
                raise ValueError("Missing photograph")
        caption = (
            f"Misses {total(r, before, 'missed')} → {total(r, after, 'missed')}     "
            f"False lines {total(r, before, 'false')} → {total(r, after, 'false')}     "
            f"Marked length covered {total(r, before, 'coveredM'):.1f} → {total(r, after, 'coveredM'):.1f} m"
        )
        pen.text((gap, y + h + 5), caption, font=font(14), fill=ink)
        examples.append(dict(id=r["id"], category=label, area=r["panel"], tile=r["tile"]))
    pen.text(
        (gap, paper.height - 24), "Imagery and survey geometry © swisstopo", font=font(13), fill=ink
    )
    paper.save(out / "fresh-roof-shapes.jpg", quality=94, subsampling=0)
    return examples


def table_line(label, out, a, b):
    v, w = out[a], out[b]
    left, right = v["all"], w["all"]
    return (
        f"| {label} | {out['roofs']} | {w['changes']} | {left['missed']} → {right['missed']} | "
        f"{left['false']} → {right['false']} | {left['full']} → {right['full']} | "
        f"{left['coveredM']:.2f} → {right['coveredM']:.2f} m | {left['markedM']:.2f} m | "
        f"{v['faces']['matched']} → {w['faces']['matched']} |"
    )


def main():
    rows = saved(OUT / "scores.json.gz")
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if (
        len(rows) != len(drawings)
        or len(rows) != seal["roofs"]
        or {r["id"] for r in rows} != set(drawings)
    ):
        raise ValueError("Different score and drawing rosters")
    fresh = [r for r in rows if r["panel"] in benchmark.roster.SHEETS]
    groups = {
        "Independent survey roofs": fresh,
        "Mooroolbark human edits": [r for r in rows if r["panel"] == "human"],
        "24 Cambridge Road": [r for r in rows if r["id"] == benchmark.trial.v45.TARGET],
        "Earlier complete survey roofs": [
            r for r in rows if r["panel"] not in (*benchmark.roster.SHEETS, "human")
        ],
    }
    result = {k: summarize(v) for k, v in groups.items()}
    by = {k: summarize([r for r in fresh if r["group"] == k]) for k in GROUPS}
    assert sum(s["roofs"] for s in by.values()) == len(fresh)
    examples = figures(fresh, drawings)
    atomic_json(
        OUT / "comparison.json", dict(groups=result, freshBySurveyShape=by, examples=examples)
    )
    header = [
        "| Roofs and inputs | Roofs | Changed | Misses | False positives | Full lines | Marked length covered | Total marked length | Matched faces |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines = [
        "# Roof shapes across two independent survey areas",
        "",
        f"[Open the Cambridge drawing in Scenes]({LIVE})",
        "",
        "Each pair gives v46.1 first and v47 second.",
        "",
        *header,
    ]
    for k, s in result.items():
        for i, (a, b) in enumerate(zip(VERSIONS[::2], VERSIONS[1::2], strict=True)):
            if i and k in ("Mooroolbark human edits", "24 Cambridge Road"):
                continue
            lines.append(table_line(k + (", aerial and laser" if i else ", aerial"), s, a, b))
    for desc, a, b in (
        ("Aerial imagery", *VERSIONS[:2]),
        ("Aerial imagery and independent laser heights", *VERSIONS[2:]),
    ):
        lines += ["", "## " + desc + " by surveyed shape", "", *header]
        for k, s in by.items():
            lines.append(table_line(k, s, a, b))
    cfg = json.loads((OUT / "training.json").read_bytes())
    img = json.loads((OUT / "image-training.json").read_bytes())
    meta = json.loads((OUT / "image-selection.json").read_bytes())
    seams = json.loads((OUT / "seam-selection.json").read_bytes())
    lines += [
        "",
        "## Roof drawings",
        "",
        "The first rows show the median gain in covered length among improved roofs of each pictured shape with no additional false positives. The final row shows the largest increase in false positives, when one occurred. These examples were selected after the predictions were frozen and scored.",
        "",
        "![Original aerial, baseline, new model and survey](fresh-roof-shapes.jpg)",
        "",
        "## Training and evaluation",
        "",
        f"The geometry selector was trained on {len(cfg['trainingIds'])} physical buildings and tuned on {len(cfg['calibrationIds'])} others. Within the training pool, the aerial network used {len(img['imageIds'])} roofs for fitting and {len(img['epochSelectionIds'])} for choosing its training duration. The aerial selectors used the other {len(meta['trainingIds'])} buildings. All models and operating points were fixed before scoring the two new areas.",
        "",
        "The geometric model compares gables, roofs with one or two hip ends, pyramids, and intersecting wings. Where laser heights are available, adjacent fitted planes determine the position and extent of their shared creases. The aerial network predicts ridges, hips, valleys and the broad roof form. Calibration determines which proposed layouts and boundary labels can replace the earlier drawing.",
        "",
        "The two new Swiss survey sheets are 1168-41 and 1168-33, with 96 separate buildings apiece. Only their footprints and registered imagery or laser heights were used to predict. Survey crease labels were opened after the drawing seal. The older surveys and local edits are regression checks. The shape groups count folds in the survey. The no-mark group can include flat and single-slope roofs. The Mooroolbark edits are partial, so only a conflicting drawn role counts as a false positive there.",
        "",
        "Matching uses the same one-to-one angle, distance and overlap checks as v46.1. Length counts the surveyed length within 0.5 m of a same-role prediction, and full lines require at least 90% mutual overlap. Face matching uses the existing overlap score. Each altered line must border two real faces, and the face union must cover the footprint.",
        "",
        f"The aerial boundary selector changed {seams['selected']} calibration roofs and the aerial whole-roof selector changed {meta['calibration']['selected']}. The per-family operating points and before-and-after values are recorded below.",
        "",
        "[Measurements](comparison.json) · [Per-roof scores](scores.json.gz) · [Frozen drawing IDs and hashes](drawing-seal.json) · [Geometry training](training.json) · [Aerial training](image-training.json) · [Aerial shape decisions](image-selection.json) · [Boundary decisions](seam-selection.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

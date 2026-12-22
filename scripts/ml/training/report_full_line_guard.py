"""Show the corrected local crease and a completed line on the untouched survey."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, MultiPoint

from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import evaluate_full_line_guard as study
from .prepare_parallel_folds import saved
from .report_roof_structure import font
from .report_valley_endpoint_drawing import panel, url
from .valley_span_metrics import line_match_pairs


def surveyed(row):
    tile = row["tile"]
    folder, manifest, _ = study.sources(row["panel"])
    labels = study.earlier.run.old.prior.data.labels
    uid, im, _, g, shift, tri = next(
        z
        for z in labels.crests.registered_roofs(
            folder, tile, study.earlier.earlier.read(manifest)["tiles"][tile]
        )
        if z[0] == row["id"]
    )
    return im, g, labels.swiss_lines(tri, g, shift)["valley"]


def display(rows, file):
    cols = [
        ("Original aerial", None),
        ("v33.2", "#ffac61"),
        ("v35", "#e7bd54"),
        ("v35.1", "#4de9be"),
        ("Measured valley", "#daa2ff"),
    ]
    w, h = 213, 138
    photo = Image.new("RGB", (w * 5 + 8, (h + 51) * len(rows) + 24), "#f7f6ef")
    pen = ImageDraw.Draw(photo)
    for j, (name, _) in enumerate(cols):
        pen.text((6 + j * w, 4), name, font=font(14, True), fill="#173e35")
    for i, (title, description, im, roi, points) in enumerate(rows):
        y = 25 + (h + 51) * i
        pen.text((7, y), title, font=font(16, True), fill="#173e35")
        for j, ((_, colour), q) in enumerate(zip(cols, points, strict=True)):
            photo.paste(panel(im, roi, q, colour, w - 3, h), (5 + j * w, y + 21))
        pen.text((7, y + 23 + h), description, font=font(13), fill="#254c40")
    photo.save(file, quality=95)


def measured(row, reference, im, g, refs, base, previous, title, note):
    target = np.asarray(refs[reference])
    p_m = (target * g).tolist()
    points = [[]]
    rates = {}
    for v in study.V:
        lines = [q["points"] for q in base[v]["lines"] if q["kind"] == "valley"]
        matches = line_match_pairs(
            (np.asarray(refs) * g).tolist(), (np.asarray(lines) * g).tolist()
        )
        index = dict(matches).get(reference)
        if index is not None:
            xy = lines[index]
        elif v == study.V[1] and previous:
            xy = previous[0]["points"]
        else:
            xy = None
        points.append([xy] if xy is not None else [])
        if xy is not None:
            drawn, truth = LineString(np.asarray(xy) * g), LineString(p_m)
            rates[v] = dict(
                markCoveredPct=round(
                    100
                    * truth.intersection(drawn.buffer(0.5, cap_style="flat")).length
                    / truth.length,
                    1,
                ),
                predictedSupportedPct=round(
                    100
                    * drawn.intersection(truth.buffer(0.5, cap_style="flat")).length
                    / drawn.length,
                    1,
                ),
                predictedM=round(drawn.length, 3),
                markedM=round(truth.length, 3),
            )
    points.append([target.tolist()])
    roi = MultiPoint(np.concatenate([p for coll in points for p in coll])).envelope.buffer(1.5 / g)
    return (title, note, im, roi, points), rates


def main():
    rows = saved(study.OUT / "scores.json.gz")
    graphs = study.drawings()
    prior = study.earlier.drawings()
    photos = []
    examples = []
    local_id = "4fa078ff5ac6a8d4"
    local = next(r for r in rows if r["panel"] == "human" and r["id"] == local_id)
    _, im, _, g, marks = next(
        z
        for z in study.earlier.run.human.references(("human", "Mooroolbark", ""))
        if z[0] == local_id
    )
    refs = marks["valley"]
    gained = set(local[study.V[-1]]["matches"]) - set(local[study.V[1]]["matches"])
    k = next(iter(gained)) if gained else 0
    loc = next(rec for rec, _, o, *_ in human_cases(Path("data")) if o["id"] == local_id)
    a, rates = measured(
        local,
        k,
        im,
        g,
        refs,
        graphs["human", local_id],
        prior["human", local_id]["changes"],
        "7 Greenville Street, Mooroolbark",
        "The protected model keeps the crease beside the solar panels. All four human-marked valleys match again.",
    )
    photos.append(a)
    examples.append(
        dict(
            roof=local_id,
            reference=k,
            rates=rates,
            viewer=url(loc["scene"], local_id, "valleyguard"),
        )
    )
    confirmation = [
        r
        for r in rows
        if r["panel"] == "confirmation"
        and set(r[study.V[-1]]["whole"]) - set(r[study.V[0]]["whole"])
    ]
    if confirmation:
        r = max(confirmation, key=lambda x: x[study.V[-1]]["coveredM"] - x[study.V[0]]["coveredM"])
        k = min(set(r[study.V[-1]]["whole"]) - set(r[study.V[0]]["whole"]))
        im, g, refs = surveyed(r)
        a, rates = measured(
            r,
            k,
            im,
            g,
            refs,
            graphs[r["panel"], r["id"]],
            [],
            "Northern survey, tile " + r["tile"],
            "",
        )
        x, y = rates[study.V[0]], rates[study.V[-1]]
        a = (
            a[0],
            f"The stroke extends {y['predictedM'] - x['predictedM']:.2f} m along the same crease. It covers {x['markCoveredPct']:.1f}% to {y['markCoveredPct']:.1f}% of the marked valley.",
            *a[2:],
        )
        photos.append(a)
        examples.append(dict(roof=r["id"], tile=r["tile"], reference=k, rates=rates))
    display(photos, study.OUT / "before-and-after.jpg")
    atomic_json(study.OUT / "pictured-roofs.json", examples)


if __name__ == "__main__":
    main()

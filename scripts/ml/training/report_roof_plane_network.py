"""Show full roof drawings on the same pixels as the independent survey and local edits."""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_roof_plane_network as run
from . import report_measured_valleys as former
from .report_missing_valleys import NAMES, local_viewer
from .report_roof_structure import font

OUT = run.roster.OUT
COLOURS = {"ridge": "#54eeae", "hip": "#8bdfff", "valley": "#fc8adb", "apex": "#ffe07b"}


def crop(photo, roof, graph, width=288, height=197):
    lower = np.array(roof.bounds[:2])
    upper = np.array(roof.bounds[2:])
    step = max((upper[0] - lower[0]) / (width - 22), (upper[1] - lower[1]) / (height - 22))
    origin = (lower + upper - np.array([width, height]) * step) / 2
    image = photo.transform(
        (width, height),
        Image.Transform.AFFINE,
        (step, 0, origin[0], 0, step, origin[1]),
        resample=Image.Resampling.BICUBIC,
    ).convert("RGB")
    if graph is None:
        return image
    pen = ImageDraw.Draw(image)

    def coords(points):
        return [tuple(p) for p in (np.asarray(points) - origin) / step]

    for line in graph["lines"]:
        p = coords(line["points"])
        pen.line(p, fill="#1c2936", width=4)
        pen.line(p, fill=COLOURS[line["kind"]], width=2)
    for apex in graph["apexes"]:
        x, y = coords([apex["point"]])[0]
        pen.ellipse((x - 2.2, y - 2.2, x + 2.2, y + 2.2), fill=COLOURS["apex"], outline="#36444a")
    return image


def reference_graph(refs):
    return dict(
        lines=[dict(kind=k, points=p) for k in ("ridge", "hip", "valley") for p in refs[k]],
        apexes=[dict(point=p) for p in (refs["apex"] or [])],
    )


def duplicate_checks(drawings, *, after=run.AFTER, destination=OUT):
    flagged = list(csv.DictReader((run.roster.prior.OUT / "fresh-false-strokes.csv").open()))
    flagged = [q for q in flagged if q["reason"] == "Alongside an earlier valley"]
    cases = {}
    for q in flagged:
        cases.setdefault(q["tile"], []).append(q)
    records = []
    for tile, rows in cases.items():
        needed = {q["roof"] for q in rows}
        for uid, _, _, g, refs, _, _ in run.references(run.roster.prior.AREA, tile):
            if uid not in needed:
                continue
            record = drawings[uid]
            layers = {}
            for v in (run.BEFORE, after):
                drawn = [p for p in record[v]["lines"] if p["kind"] == "valley"]
                accepted = former.accepted(refs["valley"], drawn, g)
                layers[v] = (drawn, accepted)
            for q in rows:
                if q["roof"] != uid:
                    continue
                flagged_points = json.loads(q["points"])
                d = dict(roof=uid, originalStroke=q["stroke"])
                for v, (drawn, accepted) in layers.items():
                    # An unmatched line must occupy the flagged stroke AND still have
                    # a distinct parallel companion. A single correct replacement is clean.
                    wrong = [
                        p
                        for p in drawn
                        if p["id"] not in accepted
                        and former.nearby(flagged_points, [p["points"]], g, 0.7, 15, 0.5)
                    ]
                    d[v] = any(
                        former.nearby(
                            p["points"],
                            [j["points"] for j in drawn if j["id"] != p["id"]],
                            g,
                            1.5,
                            12,
                            0.55,
                        )
                        for p in wrong
                    )
                    d[v + " nearby matched"] = any(
                        former.nearby(flagged_points, [p["points"]], g, 1.5, 17, 0.4)
                        for p in drawn
                        if p["id"] in accepted
                    )
                records.append(d)
    atomic_json(
        destination / "parallel-recheck.json",
        dict(toleranceM=0.7, originalFlags=len(flagged), rows=records),
    )
    return records


def illustrations(
    scores,
    drawings,
    *,
    after=run.AFTER,
    destination=OUT,
    fresh_panel=run.roster.FRESH,
    references=run.references,
    mode="roofgeometry",
):
    # Include named local failures and both directions of whole-roof change on the new sheet.
    local = [r for r in scores if r["panel"] == "human"]
    links = [
        dict(
            id=r["id"],
            address=NAMES[r["id"]],
            viewer=local_viewer(r["id"], mode),
            before=local_viewer(r["id"], "missingvalleys"),
        )
        for r in local
    ]
    chosen = [
        next(r for r in local if NAMES[r["id"]] == n)
        for n in ("7 Greenville Street", "29 Cambridge Road")
    ]
    fresh = [
        r
        for r in scores
        if r["panel"] == fresh_panel
        and r[after]["valley"]["marked"]
        and r[after]["faces"]["marked"] >= 4
    ]

    def quality(r):
        a, b = (r[v] for v in (run.BEFORE, after))
        return (
            b["faces"]["matched"] - a["faces"]["matched"],
            b["valley"]["matched"] - a["valley"]["matched"],
        )

    gains = sorted((r for r in fresh if quality(r)[0] > 0 and quality(r)[1] > 0), key=quality)
    losses = sorted((r for r in fresh if quality(r)[1] < 0 or quality(r)[0] < 0), key=quality)
    if gains:
        chosen.append(gains[len(gains) // 2])
    if losses:
        chosen.append(losses[len(losses) // 2])
    width, height = 288, 197
    sheet = Image.new("RGB", (4 * width + 50, 81 + len(chosen) * (height + 43) + 30), "#f1f3ed")
    pen = ImageDraw.Draw(sheet)
    pen.text((12, 9), "Whole roof geometry", font=font(24, True), fill="#19382e")
    x = 590
    for k, col in COLOURS.items():
        pen.line((x, 25, x + 22, 25), fill="#53615d", width=6)
        pen.line((x, 25, x + 22, 25), fill=col, width=3)
        pen.text((x + 28, 15), k.capitalize(), fill="#253b36", font=font(16))
        x += 137
    for i, h in enumerate(
        ("Original aerial", "Previous model", "Whole-roof model", "Human or survey reference")
    ):
        pen.text((12 + i * (width + 8), 51), h, font=font(16, True), fill="#244437")
    examples = []
    for j, r in enumerate(chosen):
        uid = r["id"]
        _, im, roof, _, refs, _, _ = next(
            row for row in references(r["panel"], r["tile"]) if row[0] == uid
        )
        graph = drawings[uid]
        name = NAMES.get(uid, "Swiss survey " + r["tile"] + " · " + uid[3:11])
        a, b = (r[v] for v in (run.BEFORE, after))
        top = 77 + j * (height + 43)
        pen.text(
            (12, top),
            f"{name}   ·   {a['faces']['matched']} → {b['faces']['matched']} of {b['faces']['marked']} reference faces   ·   {a['valley']['matched']} → {b['valley']['matched']} of {b['valley']['marked']} marked valleys",
            fill="#244437",
            font=font(15, True),
        )
        for i, layer in enumerate((None, graph[run.BEFORE], graph[after], reference_graph(refs))):
            sheet.paste(crop(im, roof, layer, width, height), (12 + i * (width + 8), top + 25))
        examples.append(dict(id=uid, panel=r["panel"], title=name))
    pen.text(
        (12, sheet.height - 29),
        "Surveyed Swiss aerials and roof geometry © swisstopo. Each row uses one registered crop for all four views.",
        font=font(14),
        fill="#394c43",
    )
    sheet.save(destination / "before-after.jpg", quality=92)
    atomic_json(destination / "examples.json", dict(local=links, examples=examples))


def main():
    run.old.run.train.dev.init()
    scores = run.saved(run.SCORE)
    drawings = {r["id"]: r for r in run.saved(run.DRAW)}
    summary = json.loads((OUT / "comparison.json").read_bytes())
    checks = duplicate_checks(drawings)
    illustrations(scores, drawings)
    previous = json.loads((run.roster.prior.OUT / "comparison.json").read_bytes())["panels"]
    for name in run.roster.PANELS[:-1]:
        earlier = previous[name][run.BEFORE]
        d = summary[name][run.BEFORE]
        if (
            d["valley"]["missed"],
            d["valley"]["contradicted"],
            d["valley"]["full"],
            d["faces"]["matched"],
        ) != (
            earlier["missed"],
            earlier["false"],
            earlier["fullValleys"],
            earlier["correctFaces"],
        ) or abs(d["valley"]["coveredM"] - earlier["coveredM"]) > 0.01:
            raise ValueError(f"Earlier benchmark disagrees on {name}")
    print(
        "Original benchmark reproduced. Flagged parallel sites",
        sum(q[run.BEFORE] for q in checks),
        "to",
        sum(q[run.AFTER] for q in checks),
        "out of",
        len(checks),
        flush=True,
    )


if __name__ == "__main__":
    main()

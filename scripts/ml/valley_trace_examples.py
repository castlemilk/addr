"""Render representative gains and losses from the frozen test, on its registered aerial pixels."""

import gzip
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import valley_traces as model
from .evaluate_valley_review import pixel_references
from .evaluate_valley_traces import OUT, cases, frozen
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_training import atomic_json
from .training.train_valley_traces import baseline
from .training.valley_endpoint_cases import snapshot

W, H = 340, 222
TOP = 32
LEFT, RIGHT, REFERENCE = "#f8ab62", "#4be3dc", "#ffffff"


def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "/System/Library/Fonts/Helvetica.ttc", size, index=1 if bold else 0
        )
    except OSError:
        return ImageFont.load_default(size=size)


def dashed(pen, start, end):
    a, b = np.asarray(start), np.asarray(end)
    length = np.linalg.norm(b - a)
    if length < 1:
        return
    direction = (b - a) / length
    for i in np.arange(0, length, 8):
        pen.line(
            [tuple(a + i * direction), tuple(a + min(length, i + 4) * direction)],
            fill=REFERENCE,
            width=2,
        )


def image_pair(case, target, note):
    ident, im, roof, g, refs, world, _ = case
    snap = snapshot(im, roof, g)
    tr, checks = baseline(snap, im, roof, g)
    drawing = tr["lines"]
    new, queue = model.propose(im, roof, g, checks, drawing)
    before = [r for r in drawing if r["kind"] == "valley"] + checks
    after = [r for r in new if r["kind"] == "valley"] + queue
    old_pairs = dict(line_match_pairs(refs, world([r["points"] for r in before]).tolist()))
    new_pairs = dict(line_match_pairs(refs, world([r["points"] for r in after]).tolist()))
    source = pixel_references(refs, world)
    if target is None:

        def arrived(p, ref):
            if np.linalg.norm(ref - p[::-1], axis=1).sum() < np.linalg.norm(ref - p, axis=1).sum():
                p = p[::-1]
            from shapely import distance, points

            return (
                (distance(roof.boundary, points(ref)) * g <= 0.20)
                & (np.linalg.norm(ref - p, axis=1) * g <= 0.35)
                & (distance(roof.boundary, points(p)) * g <= 0.15)
            )

        target = next(
            i
            for i in new_pairs
            if (
                arrived(np.array(after[new_pairs[i]]["points"]), source[i])
                & ~(
                    arrived(np.array(before[old_pairs[i]]["points"]), source[i])
                    if i in old_pairs
                    else np.zeros(2, bool)
                )
            ).any()
        )
    ref = source[target]
    # Frame the relevant wing while retaining several metres of the adjoining roof and eave.
    span = max(
        8 / g,
        1.65 * np.linalg.norm(ref[1] - ref[0]),
        min(roof.bounds[2] - roof.bounds[0], roof.bounds[3] - roof.bounds[1]) * 0.75,
    )
    width = max(16, round(span * W / H))
    height = max(12, round(span))
    corner = np.round(ref.mean(axis=0) - [width / 2, height / 2]).astype(int)
    chip = (
        im.crop((*corner, *(corner + [width, height])))
        .convert("RGB")
        .resize((W, H), Image.Resampling.BILINEAR)
    )

    def xy(p):
        return ((np.asarray(p) - corner + 0.5) * [W / width, H / height] - 0.5).tolist()

    cells = []
    for lines, pairs, color in ((before, old_pairs, LEFT), (after, new_pairs, RIGHT)):
        pic = chip.copy()
        pen = ImageDraw.Draw(pic)
        for j, r in enumerate(lines):
            a, b = xy(r["points"])
            highlight = j == pairs.get(target)
            pen.line([tuple(a), tuple(b)], fill=color, width=5 if highlight else 2)
            if highlight:
                for x, y in (a, b):
                    pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        a, b = xy(ref)
        dashed(pen, a, b)
        cells.append(pic)
    return cells, dict(
        building=ident,
        mark=target + 1,
        matchedV5=target in old_pairs,
        matchedV7=target in new_pairs,
        note=note,
    )


def main():
    frozen()
    rows = json.loads(gzip.decompress((OUT / "verify-roofs.json.gz").read_bytes()))
    # Choose the first roof by stable identifier in each category, with 1–5 usable marks for legibility.
    ordered = sorted(
        (r for r in rows if 1 <= r["marked"] <= 5), key=lambda r: (r["area"], r["building"])
    )
    chosen = []
    for group, predicate in (
        (
            "Eave reached",
            lambda r: (
                r["region"] == "Bern"
                and r["after"]["reachingCorrectEave"] > r["before"]["reachingCorrectEave"]
                and not r["lost"]
            ),
        ),
        ("Valley recovered", lambda r: r["region"] == "Christchurch" and bool(r["gained"])),
        ("Valley missed", lambda r: len(r["lost"]) > len(r["gained"])),
    ):
        row = next(
            (
                r
                for r in ordered
                if predicate(r) and all(c[1]["building"] != r["building"] for c in chosen)
            ),
            None,
        )
        if row:
            chosen.append((group, row))
    pending = defaultdict(dict)
    for n, (note, row) in enumerate(chosen):
        target = (
            None
            if note == "Eave reached"
            else row["gained" if note == "Valley recovered" else "lost"][0] - 1
        )
        pending[(row["area"], "v7-bern" if row["region"] == "Bern" else "v7-nz")][
            row["building"]
        ] = (n, target, note, row["region"])
    sheet = Image.new("RGB", (2 * W + 28, 46 + len(chosen) * (H + TOP + 13) + 24), "#132323")
    pen = ImageDraw.Draw(sheet)
    pen.text((10, 10), "v5 · current", font=font(19, True), fill=LEFT)
    pen.text((W + 18, 10), "v7 · experimental", font=font(19, True), fill=RIGHT)
    receipt = {}
    for job, required in pending.items():
        for case, _ in cases(job):
            if case[0] not in required:
                continue
            n, target, note, area = required.pop(case[0])
            cells, row = image_pair(case, target, note)
            h = 43 + n * (H + TOP + 13)
            pen.text((10, h), f"{area}  ·  {note}", font=font(17, True), fill="white")
            for c, cell in enumerate(cells):
                sheet.paste(cell, (10 + c * (W + 8), h + TOP))
            receipt[n] = dict(area=job[0], **row)
            if not required:
                break
    if len(receipt) != len(chosen):
        raise ValueError("A selected example is missing")
    pen.text(
        (10, sheet.height - 25),
        "White dashes show the survey or laser reference. Coloured lines show the model.",
        font=font(14),
        fill="#f5f2e9",
    )
    sheet.save(OUT / "fresh-examples.jpg", quality=93)
    atomic_json(OUT / "fresh-examples.json", [receipt[n] for n in sorted(receipt)])


if __name__ == "__main__":
    main()

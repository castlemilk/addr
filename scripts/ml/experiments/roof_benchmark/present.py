"""Render registered evidence at the same scale within each comparison."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import shape

from ..address_presentation import font
from .cases import HERE, ROOT

INK = "#173530"
MUTED = "#4d655d"
PAPER = "#f6f5ef"
COLORS = {
    "ridge": "#ffda65",
    "valley": "#ff749c",
    "hip": "#71d7ff",
    "apex": "#fff7cf",
    "roof": "#3df0b0",
    "wall": "#ffffff",
}
PALETTE = ["#76f1d1", "#ffd386", "#88d9fd", "#d4a7ff", "#ff9a94", "#a9e363"]
USES = {
    "residential": "Residential",
    "commercial": "Commercial",
    "school": "School",
    "industrial_storage": "Industrial / storage",
    "healthcare": "Healthcare",
}


def payload(root):
    script = (root / "benchmark-data.js").read_text()
    return json.loads(script.removeprefix("window.ROOF_BENCHMARK=").removesuffix(";\n"))


def photo(root, row, size, *, review=False, overlays=True):
    house = "footprint" in row
    outline = row.get("footprint") if house else row["outlines"]["dual_prompt"]
    target = shape(outline or row["wall"])
    if not house:
        target = target.union(shape(row["wall"]))
    frame = np.array(row["frame"])

    def to_pixel(points):
        xy = np.asarray(points)
        return np.c_[xy, np.ones(len(xy))] @ frame

    xmin, ymin, xmax, ymax = target.bounds
    p = to_pixel([(xmin, ymin), (xmax, ymax)])
    center = p.mean(axis=0)
    span = np.maximum(np.ptp(p, axis=0), 25) * 1.2
    scale = max(span[0] / size[0], span[1] / size[1])
    wh = scale * np.array(size)
    left, top = np.maximum(0, np.minimum(row["size"] - wh, center - wh / 2))
    with Image.open(root / row["image"]) as source:
        tile = source.convert("RGB").transform(
            size,
            Image.Transform.AFFINE,
            (scale, 0, left, 0, scale, top),
            resample=Image.Resampling.BICUBIC,
        )

    def points(coords):
        return [tuple(p) for p in (to_pixel(coords) - [left, top]) / scale]

    if not overlays:
        return tile
    features = (
        row["reviewed_features"]
        if review
        else row["features"]
        if house
        else (row["measured"] or row["rgb"])["features"]
    )
    draw = ImageDraw.Draw(tile)
    for i, f in enumerate(features):
        if f["kind"] != "face":
            continue
        poly = shape(f["geometry"])
        mask = Image.new("L", size)
        m = ImageDraw.Draw(mask)
        m.polygon(points(poly.exterior.coords), fill=47)
        for hole in poly.interiors:
            m.polygon(points(hole.coords), fill=0)
        tile.paste(PALETTE[i % len(PALETTE)], (0, 0, *size), mask)

    def boundary(g, color, dashed=False):
        if not g:
            return
        geom = shape(g)
        for piece in geom.geoms if geom.geom_type == "MultiPolygon" else [geom]:
            for ring in [piece.exterior, *piece.interiors]:
                line = points(ring.coords)
                if not dashed:
                    draw.line(line, fill=color, width=2)
                    continue
                for a, b in zip(line[:-1], line[1:], strict=True):
                    a, b = np.array(a), np.array(b)
                    n = np.linalg.norm(b - a)
                    if n < 0.01:
                        continue
                    for start in np.arange(0, n, 9):
                        draw.line(
                            [
                                tuple(a + (b - a) * start / n),
                                tuple(a + (b - a) * min(start + 4, n) / n),
                            ],
                            fill=color,
                            width=1,
                        )

    if not house:
        boundary(row["wall"], COLORS["wall"], True)
    boundary(outline, COLORS["roof"])
    for f in features:
        kind = f["kind"]
        if kind == "face":
            continue
        geom = shape(f["geometry"])
        if kind == "apex":
            x, y = points(geom.coords)[0]
            draw.ellipse(
                (x - 3.6, y - 3.6, x + 3.6, y + 3.6),
                fill=COLORS["apex"],
                outline="#584d22",
                width=1,
            )
        elif kind in COLORS:
            p = points(geom.coords)
            draw.line(p, fill="#182d2b", width=4)
            draw.line(p, fill=COLORS[kind], width=2)
    return tile


def legend(draw, x, y, include_walls=True):
    for kind, text in [
        ("roof", "Roof edge"),
        ("ridge", "Ridge"),
        ("valley", "Valley"),
        ("hip", "Hip"),
        ("apex", "Apex point"),
    ] + ([("wall", "City walls")] if include_walls else []):
        if kind == "apex":
            draw.ellipse((x, y + 4, x + 11, y + 15), fill=COLORS[kind], outline=INK)
        else:
            draw.rounded_rectangle(
                (x, y + 7, x + 24, y + 13), 2, fill=COLORS[kind], outline="#587167"
            )
        dx = 18 if kind == "apex" else 31
        draw.text((x + dx, y), text, font=font(15), fill=INK)
        x += dx + draw.textlength(text, font=font(15)) + 21


def form_comparison(root, rows):
    path = root / "roof-form-trial.json"
    if not path.exists():
        return
    trial = json.loads(path.read_bytes())
    by_id = {r["id"]: r for r in rows}
    examples = trial["rows"]
    columns, card_w, card_h = 4, 285, 216
    height = 105 + ((len(examples) + columns - 1) // columns) * card_h + 42
    canvas = Image.new("RGB", (columns * card_w + 30, height), PAPER)
    pen = ImageDraw.Draw(canvas)
    results = trial["regression"]
    pen.text((20, 12), "Roof form on the Melbourne comparison sites", font=font(33, True), fill=INK)
    pen.text(
        (21, 62),
        f"Correct classifications   Previous {results['original']['correct']}/{len(examples)}"
        f"    ·    Image classifier {results['aerial']['correct']}/{len(examples)}"
        f"    ·    Always flat {results['majority']['correct']}/{len(examples)}",
        font=font(19),
        fill=MUTED,
    )
    for i, ex in enumerate(examples):
        row = by_id[ex["id"]]
        x, y = 20 + (i % columns) * card_w, 101 + (i // columns) * card_h
        # Show just the detected boundary and mapped walls on the same registered crop.
        overlay = {**row, "measured": None, "rgb": {"features": []}}
        canvas.paste(photo(root, overlay, (card_w - 14, 134)), (x, y))
        pen.text(
            (x, y + 139), "Mapped form   " + ex["family"].title(), font=font(17, True), fill=INK
        )
        pen.text(
            (x, y + 163),
            "Previous    " + (ex["original"] or "No detection"),
            font=font(15),
            fill=MUTED,
        )
        pen.text(
            (x, y + 185),
            "Trial            " + (ex["aerial"] or "No detection"),
            font=font(15),
            fill="#116649" if ex["aerial"] == ex["family"] else "#873f31",
        )
    pen.text(
        (20, height - 30),
        "Green outline = detection. Dashed white = mapped walls.  City of Melbourne, May 2018 · CC BY 4.0",
        font=font(15),
        fill=MUTED,
    )
    canvas.save(root / "roof-form-comparison.png")


def generate(root):
    data = payload(root)
    shutil.copyfile(HERE / "viewer.html", root / "index.html")
    house = data["house"]
    if house:
        canvas = Image.new("RGB", (1340, 590), PAPER)
        pen = ImageDraw.Draw(canvas)
        pen.text((24, 16), "27 Cambridge Road", font=font(38, True), fill=INK)
        pen.text(
            (25, 68),
            "Modelled roof structure and the saved review on the same aerial image",
            font=font(20),
            fill=MUTED,
        )
        labels = ["Original aerial", "Extracted faces and folds", "Reviewed folds"]
        for i, label in enumerate(labels):
            left = 24 + i * 437
            canvas.paste(
                photo(root, house, (420, 345), review=i == 2, overlays=i != 0), (left, 142)
            )
            pen.text((left, 109), label, font=font(19, True), fill=INK)
        legend(pen, 25, 504, False)
        pen.text(
            (25, 545),
            "The model uses estimated 2.7 m eaves and a 4.8 m crest. The review includes hips absent from the gabled model.",
            font=font(17),
            fill=MUTED,
        )
        canvas.save(root / "cambridge-roof-lines.png")
    rows = data["rows"]
    form_comparison(root, rows)
    examples = []
    for use in USES:
        covered = [r for r in rows if r["use"] == use and r["measured"]]
        if covered:
            examples.append(max(covered, key=lambda r: r["iou"]["dual_prompt"]))
    if not examples:
        return
    canvas = Image.new("RGB", (1360, 825), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.text((25, 16), "Melbourne roof structure", font=font(38, True), fill=INK)
    pen.text(
        (26, 67),
        "Five building uses, each shown over its May 2018 aerial image",
        font=font(20),
        fill=MUTED,
    )
    legend(pen, 27, 108)
    for i, r in enumerate(examples):
        col = i % 3
        line = i // 3
        left = 25 + col * 440
        top = 150 + line * 320
        canvas.paste(photo(root, r, (425, 230)), (left, top))
        pen.text((left, top + 237), USES[r["use"]], font=font(20, True), fill=INK)
        title = r["name"] or r["address"].split(" 3")[0].title()
        pen.text((left, top + 265), title, font=font(16), fill=INK)
        pen.text(
            (left, top + 287),
            f"{r['measured']['counts'].get('face', 0)} fitted faces   ·   {r['iou']['dual_prompt']:.0%} overlap with city walls",
            font=font(14),
            fill=MUTED,
        )
    left, top = 905, 498
    for i, line in enumerate(
        [
            "Reading the outlines",
            "Solid green follows the detected roof.",
            "Dashed white follows mapped walls.",
            "Coloured patches are fitted roof faces.",
            "Unfilled areas have insufficient height support.",
        ]
    ):
        pen.text(
            (left, top + i * 32),
            line,
            font=font(20 if i == 0 else 15, i == 0),
            fill=INK if i == 0 else MUTED,
        )
    pen.text(
        (25, 793),
        "City of Melbourne aerial imagery, building footprints and digital surface model · CC BY 4.0",
        font=font(14),
        fill=MUTED,
    )
    canvas.save(root / "melbourne-examples.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    generate(cli.parse_args().root)

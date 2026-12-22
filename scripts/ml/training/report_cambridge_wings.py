"""Render live source-pixel drawings and compare corner movements with independent approved eaves."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from .. import roof_eave_keypoints
from ..scene_roof_network import read_source
from .check_pitched_wing_corners import OUT, WORK
from .small_eave_returns import read, write
from .train_intersecting_pitches import rows


def font(size):
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def stroke(draw, a, b, colour, width):
    draw.line([tuple(a), tuple(b)], fill="#182a31", width=width + 2)
    draw.line([tuple(a), tuple(b)], fill=colour, width=width)


def board(title, subtitle, panels, footer, path):
    width, height = panels[0][1].size
    gap = 18
    out = Image.new("RGB", ((width + gap) * len(panels) + gap, height + 134), "#f7f6f1")
    d = ImageDraw.Draw(out)
    d.text((gap, 9), title, fill="#1c3638", font=font(26))
    d.text((gap, 45), subtitle, fill="#395759", font=font(16))
    for i, (label, img) in enumerate(panels):
        left = gap + (width + gap) * i
        d.text((left, 75), label, fill="#203a3d", font=font(17))
        out.paste(img, (left, 101))
    d.text((gap, height + 109), footer, fill="#304b4d", font=font(15))
    out.save(path, optimize=True)


def pictures():
    cases = {r["id"]: r for r in rows("human-evaluation")}
    a = cases["0ead4a2d63f58042"]
    graph = read(WORK / "24-live.json")["modelRetrace"]
    marks = graph["eaveKeypoints"]
    assert marks["applied"] and len(marks["moved"]) == 1
    bank = marks["moved"][0]
    i = bank["edge"]
    old, new = np.array(a["eave"]["ring"]), np.array(marks["ring"])
    with Image.open(a["image"]["path"]) as src:
        image = src.convert("RGB")
    p = new[[i, (i + 1) % len(new)]].mean(0)
    lo = np.floor(p - [24, 23]).astype(int)
    hi = lo + [48, 46]
    mag = 7
    base = image.crop((*lo, *hi)).resize((48 * mag, 46 * mag), Image.Resampling.NEAREST)
    panels = [("Original aerial", base)]
    for label, ring, colour in (
        ("Earlier outline", old, "#62dfeb"),
        ("Corrected roof corners", new, "#ffb269"),
    ):
        pane = base.copy()
        d = ImageDraw.Draw(pane)
        xy = (ring - lo) * mag
        for j in ((i - 1) % len(xy), i, (i + 1) % len(xy)):
            stroke(d, xy[j], xy[(j + 1) % len(xy)], colour, 3)
        if ring is new:
            for x, y in xy[[i, (i + 1) % len(xy)]]:
                d.rectangle((x - 5, y - 5, x + 5, y + 5), fill=colour, outline="#152b31", width=2)
        panels.append((label, pane))
    board(
        "24 Cambridge Road",
        "Right-hand projection above the paved area",
        panels,
        f"The two adjoining eaves place the short roof edge {bank['inwardM']:.2f} m inside the earlier outline.",
        OUT / "24-cambridge-eave.png",
    )
    b = cases["37ff5c02f77869d5"]
    graph = read(WORK / "29-live.json")["modelRetrace"]
    prior = next(
        row for row in map(json.loads, (WORK / "sealed.jsonl").open()) if row["id"] == b["id"]
    )
    assert not prior["before"]
    with Image.open(b["image"]["path"]) as src:
        image = src.convert("RGB")
    shell = np.array(b["eave"]["ring"])
    lo = np.maximum(0, np.floor(shell.min(0)).astype(int) - 8)
    hi = np.minimum(image.size, np.ceil(shell.max(0)).astype(int) + 8)
    width = 417
    factor = width / (hi - lo)[0]
    base = image.crop((*lo, *hi)).resize(
        (width, round((hi - lo)[1] * factor)), Image.Resampling.BILINEAR
    )
    panels = [("Earlier model · low-slope", base)]
    for label, lines in (
        ("Revised model · pitched wings", graph["lines"]),
        ("Human valley marks", b["internalLines"]),
    ):
        pane = base.copy()
        d = ImageDraw.Draw(pane)
        for q in lines:
            if q["kind"] != "valley" and (q["kind"] != "ridge" or lines is b["internalLines"]):
                continue
            xy = (np.array(q["points"]) - lo) * factor
            stroke(
                d,
                *xy,
                "#fb94d8" if q["kind"] == "valley" else "#74e4bc",
                3 if q["kind"] == "valley" else 2,
            )
        if lines is graph["lines"]:
            for j in graph["wingJunctionRouting"]["junctions"]:
                x, y = (np.asarray(j["point"]) - lo) * factor
                d.ellipse((x - 3.5, y - 3.5, x + 3.5, y + 3.5), fill="#ffdc7f", outline="#223134")
        panels.append((label, pane))
    board(
        "29 Cambridge Road",
        "Four longer valleys meet two ridge junctions on the original aerial.",
        panels,
        "Pink marks valleys. Green marks model ridges. A fifth human mark at the middle junction is shorter than one source pixel.",
        OUT / "29-cambridge-valleys.png",
    )


def approved_eaves():
    src = Path("data/reviews/eyes/experiments/roof-corners-2026-10-10/model-v1/approved.json")
    audit = []

    def iou(poly, target):
        return round(poly.intersection(target).area / poly.union(target).area, 6)

    for r in read(src):
        if r["split"] != "test":
            continue
        directory = Path("data/scenes") / r["scene"]
        scene = read(directory / "latest.json")
        im = read_source(directory, scene)
        before, target = Polygon(r["saved"]), Polygon(r["target"])
        marks = roof_eave_keypoints.locate(im, before, r["m_per_px"])
        after = Polygon(marks["ring"]) if marks and marks["moved"] else before

        audit.append(
            dict(
                scene=r["scene"],
                id=r["object_id"],
                beforeIoU=iou(before, target),
                afterIoU=iou(after, target),
                moved=bool(marks and marks["moved"]),
            )
        )
    write(OUT / "approved-eaves.json", audit)
    print(
        "Approved held-out eaves",
        len(audit),
        "adjusted",
        sum(q["moved"] for q in audit),
        flush=True,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    pictures()
    approved_eaves()

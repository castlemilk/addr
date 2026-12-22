"""Compare actual v9 and v10 outputs to their frozen roof marks in one pixel frame."""

import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from .. import roof_crest_detail as model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..valley_trace_examples import font
from . import crest_examples as plots
from .edit_crest_weights import REPORT
from .evaluate_roof_crests import OUT as V9
from .evaluate_roof_crests import read
from .prepare_roof_crests import roof_cases


def examples():
    for _, scene, obj, labels, _, image in human_cases(Path("data")):
        if obj["id"] != "a1622e674e939083":
            continue
        fr = np.asarray(scene["pixel_to_meters"])
        inv = np.linalg.inv(fr[:2])
        refs = {
            k: [((np.array(pts) - fr[2]) @ inv).tolist() for typ, pts in labels if typ == k]
            for k in ("ridge", "hip")
        }
        refs["apex"] = None
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = network.grid(scene)[1]
        yield (
            "Mooroolbark · signed roof edit",
            "V10 recovers a third marked hip on this roof. The review drawing recovers a fourth.",
            image,
            roof,
            refs,
            model.v9.predict(image, roof, g),
            model.predict(image, roof, g),
        )
        break
    info = read(REPORT / "cambridge.json")
    base = V9.parent
    ctx = read(base / "cambridge-hips/detector-input.json")
    with Image.open(base / "cambridge-hips/original.png") as crop:
        image = crop.convert("RGB")
    marks = read(base / "cambridge-network/historical-marks.json")["lines"]
    refs = {k: [m["points"] for m in marks if m["kind"] == k] for k in ("ridge", "hip")}
    refs["apex"] = None
    yield (
        "27 Cambridge Road",
        "The review lines cover 33.5% of archived ridge length. Every full marked ridge and hip is still missed.",
        image,
        Polygon(ctx["eave"]["ring"], ctx["eave"]["holes"]),
        refs,
        info["before"],
        info["after"],
    )
    rows = json.loads(gzip.decompress((REPORT / "per-roof.json.gz").read_bytes()))
    examples = [
        r
        for r in rows
        if r["country"] == "Bern"
        and r["edited"]["apex"]["matched"] > r["previous"]["apex"]["matched"]
    ]
    if not examples:
        return
    positive = min(examples, key=lambda r: (r["area"], r["id"]))
    for uid, image, roof, g, refs, _, _ in roof_cases((positive["area"], "v7-bern")):
        if uid == positive["id"]:
            yield (
                "Bern · surveyed summit",
                "A held-out roof with an additional apex within half a metre of its surveyed position.",
                image,
                roof,
                refs,
                model.v9.predict(image, roof, g),
                model.predict(image, roof, g),
            )
            return


def render():
    w, h = plots.W, plots.H
    gap = 12
    width = 4 * w + 5 * gap
    canvas = Image.new("RGB", (width, 103 + 3 * (h + 70) + 38), "#14221d")
    pen = ImageDraw.Draw(canvas)
    pen.text(
        (gap, 9), "What changed after editing the weights", font=font(28, True), fill="#eff7ee"
    )
    pen.text((gap, 51), "Ridge", font=font(16, True), fill=plots.RIDGE)
    pen.text((gap + 70, 51), "Hip", font=font(16, True), fill=plots.HIP)
    pen.text((gap + 115, 51), "●  Apex", font=font(16, True), fill=plots.APEX)
    for j, name in enumerate(("Reference", "V9", "V10 automatic", "V10 lower-confidence review")):
        pen.text((gap + j * (w + gap), 80), name, font=font(17, True), fill="#eff7ee")
    top = 104
    for title, caption, image, roof, refs, old, new in examples():
        pen.text((gap, top), title, font=font(19, True), fill="#f1f8ef")
        pen.text((gap, top + 25), caption, font=font(15), fill=plots.DIM)
        truth = dict(
            lines=[dict(kind=k, points=p) for k in ("ridge", "hip") for p in refs[k]],
            apexes=[dict(point=p) for p in refs.get("apex") or []],
        )
        for j, drawing in enumerate((truth, old, new, new["reviewCrests"])):
            canvas.paste(
                plots.tile(image, roof, drawing["lines"], drawing["apexes"]),
                (gap + j * (w + gap), top + 46),
            )
        top += h + 70
    pen.text(
        (gap, top),
        "Local references contain line marks only. Valleys are hidden in all four columns. Bern aerial and survey © swisstopo, Swiss Federal Office of Topography.",
        font=font(14),
        fill=plots.DIM,
    )
    canvas.save(REPORT / "comparison.jpg", quality=92, subsampling=0)


if __name__ == "__main__":
    render()

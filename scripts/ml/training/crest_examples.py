"""Plot actual predictions and eligible references in the same original aerial coordinates."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from .. import fold_retrace, scene_fold_model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..valley_trace_examples import font
from .evaluate_roof_crests import OUT, frozen, geometric_summits, model
from .local_roof_crests import cambridge
from .prepare_roof_crests import roof_cases

W, H, GAP = 350, 209, 14
WIDTH = W * 3 + 4 * GAP
RIDGE, HIP, APEX, DIM = "#62f5aa", "#71b8ff", "#ffda58", "#acc0b8"
BERN = ("2594-1197", "ID_01B7D8A0-F713-495A-92D8-47BE10AC6888")


def panels():
    photo, roof, old, new, points, truth = cambridge()
    yield (
        "27 Cambridge Road",
        "Archived partial drawing. The new model missed the marked crest lines.",
        photo,
        roof,
        old,
        [],
        new,
        points,
        truth,
    )
    for ident, photo, roof, g, truth, _, _ in roof_cases((BERN[0], "v7-bern")):
        if ident == BERN[1]:
            old = fold_retrace.predict(photo, roof, g)["lines"]
            result = model.predict(photo, roof, g)
            yield (
                "Bern",
                "A held-out roof where both surveyed summit positions were recovered.",
                photo,
                roof,
                old,
                geometric_summits(old, roof, g),
                result["lines"],
                result["apexes"],
                truth,
            )
            break
    else:
        raise ValueError("Illustrated surveyed building is missing")
    for _, scene, obj, labels, _, photo in human_cases(Path("data")):
        if scene["id"] != "house-25822":
            continue
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        frame = np.asarray(scene["pixel_to_meters"])
        convert = np.linalg.inv(frame[:2])
        truth = {
            k: [((np.asarray(p) - frame[2]) @ convert).tolist() for typ, p in labels if typ == k]
            for k in ("ridge", "hip")
        }
        truth["apex"] = None
        earlier = fold_retrace.scene_prediction(scene, obj, photo)
        old = scene_fold_model.trace_trial_drawing(scene, obj, photo, earlier)["lines"]
        result = model.predict(photo, roof, network.grid(scene)[1])
        yield (
            "7 Greenville Street",
            "One of five human-marked ridges was recovered. Apex positions await a human check.",
            photo,
            roof,
            old,
            [],
            result["lines"],
            result["apexes"],
            truth,
        )
        return
    raise ValueError("Greenville drawing unavailable")


def tile(photo, roof, lines, points):
    x1, y1, x2, y2 = roof.bounds
    scale = min((W - 24) / max(x2 - x1, 1), (H - 24) / max(y2 - y1, 1))
    x, y = (x1 + x2) / 2 - W / (2 * scale), (y1 + y2) / 2 - H / (2 * scale)
    out = photo.transform(
        (W, H),
        Image.Transform.AFFINE,
        (1 / scale, 0, x, 0, 1 / scale, y),
        resample=Image.Resampling.BILINEAR,
        fillcolor="#18241f",
    )
    pen = ImageDraw.Draw(out)

    def xy(p):
        return ((p[0] - x) * scale, (p[1] - y) * scale)

    for row in lines:
        if row["kind"] not in ("ridge", "hip"):
            continue
        coords = [xy(p) for p in row["points"]]
        pen.line(coords, fill="#182b25", width=4)
        pen.line(coords, fill=RIDGE if row["kind"] == "ridge" else HIP, width=2)
    for row in points:
        cx, cy = xy(row["point"])
        pen.ellipse((cx - 3.4, cy - 3.4, cx + 3.4, cy + 3.4), fill=APEX, outline="#201d0f", width=1)
    return out


def render():
    frozen()
    image = Image.new("RGB", (WIDTH, 103 + 3 * (H + 72) + 36), "#13221c")
    draw = ImageDraw.Draw(image)
    draw.text((GAP, 10), "Roof crests on the original aerial", font=font(28, True), fill="#f0faf3")
    draw.text((GAP, 51), "Ridge", font=font(16, True), fill=RIDGE)
    draw.text((GAP + 67, 51), "Hip", font=font(16, True), fill=HIP)
    draw.text((GAP + 111, 51), "●  Apex", font=font(16, True), fill=APEX)
    draw.text(
        (GAP + 216, 51),
        "Apex accuracy uses surveyed points within 0.50 m in plan view.",
        font=font(15),
        fill=DIM,
    )
    for j, title in enumerate(("Reference drawing", "Earlier drawing", "Edited weights · v9")):
        draw.text((GAP + j * (W + GAP), 82), title, font=font(16, True), fill="#eff6ed")
    top = 105
    for title, caption, photo, roof, old, old_points, new, new_points, refs in panels():
        draw.text((GAP, top), title, font=font(18, True), fill="#f5f8ee")
        draw.text((GAP, top + 25), caption, font=font(15), fill=DIM)
        ref_lines = [dict(kind=k, points=p) for k in ("ridge", "hip") for p in refs[k]]
        ref_pts = [dict(point=p) for p in refs["apex"] or []]
        for j, (lines, points) in enumerate(
            ((ref_lines, ref_pts), (old, old_points), (new, new_points))
        ):
            image.paste(tile(photo, roof, lines, points), (GAP + j * (W + GAP), top + 48))
        top += H + 72
    draw.text(
        (GAP, top + 1),
        "Local references contain line edits only. Bern’s earlier apex dots come from ridge ends and hip junctions. Valleys are hidden here.",
        font=font(14),
        fill=DIM,
    )
    image.save(OUT / "comparison.jpg", quality=92, subsampling=0)


if __name__ == "__main__":
    render()

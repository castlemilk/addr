"""Render the four actual roof drawings over the same native Cambridge aerial."""

import numpy as np
from PIL import Image, ImageDraw

from ..valley_trace_examples import font
from .edit_wing_ridges import REPORT
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest

W, H = 542, 275
MARGIN, GAP = 24, 20


def panel(photo, ring, refs, lines):
    low, high = ring.min(0), ring.max(0)
    scale = min((W - 34) / (high - low)[0], (H - 30) / (high - low)[1])
    origin = (high + low) / 2 - np.array([W, H]) / (2 * scale)
    tile = photo.transform(
        (W, H),
        Image.Transform.AFFINE,
        (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
        resample=Image.Resampling.BILINEAR,
    )
    draw = ImageDraw.Draw(tile)

    def xy(q):
        return (np.array(q) - origin) * scale

    for row in refs:
        a, b = xy(row["points"])
        length = np.linalg.norm(b - a)
        if length < 0.01:
            continue
        unit = (b - a) / length
        for start in np.arange(0, length, 9):
            path = [tuple(a + start * unit), tuple(a + min(length, start + 4.8) * unit)]
            draw.line(path, fill="#283331", width=3)
            draw.line(path, fill="#ffffff", width=2)
    for row in lines:
        if row["kind"] == "ridge":
            q = [tuple(v) for v in xy(row["points"])]
            draw.line(q, fill="#16413e", width=5)
            draw.line(q, fill="#66f1cd", width=3)
    return tile


def render():
    folder = REPORT.parent
    status = read(REPORT / "cambridge.json")
    ctx = read(folder / "cambridge-hips/detector-input.json")
    historical = read(folder / "cambridge-network/historical-marks.json")
    source = folder / "cambridge-hips/original.png"
    if {status["photo"], historical["sourceSha256"], ctx["sourceSha256"]} != {digest(source)}:
        raise ValueError("The plotted aerial or drawing reference has changed")
    with Image.open(source) as f:
        image = f.convert("RGB")
    reference = [r for r in historical["lines"] if r["kind"] == "ridge"]
    width = 2 * W + 2 * MARGIN + GAP
    row_height = H + 63
    plate = Image.new("RGB", (width, 135 + 2 * row_height + 43), "#14211f")
    pen = ImageDraw.Draw(plate)
    pen.text((MARGIN, 15), "27 Cambridge Road", font=font(29, True), fill="#f2f7f4")
    pen.text((MARGIN, 58), "Ridges on the original aerial", font=font(19), fill="#d8e3dd")
    pen.line((MARGIN, 105, MARGIN + 32, 105), fill="#66f1cd", width=4)
    pen.text((MARGIN + 43, 92), "Model ridge", font=font(17), fill="#d6e5dd")
    for x in range(201, 235, 9):
        pen.line((x, 105, x + 5, 105), fill="#fff", width=2)
    pen.text((247, 92), "Archived human ridge", font=font(17), fill="#d6e5dd")
    for r, tier in enumerate(("automatic", "review")):
        for c, (label, key, d) in enumerate(
            (("V10", "previous", status["before"]), ("V11", "edited", status["after"]))
        ):
            x = MARGIN + c * (W + GAP)
            y = 132 + r * row_height
            stats = status[tier][key]["ridge"]
            if tier == "review":
                d = d["reviewCrests"]
            name = f"{label}   {'Automatic' if tier == 'automatic' else 'With review suggestions'}"
            pen.text((x, y), name, font=font(18, True), fill="#eff8f3")
            pen.text(
                (x, y + 27),
                f"{stats['coveredM']:.1f} of {stats['markedM']:.1f} marked metres   ·   {stats['matched']} of {stats['marked']} strokes matched",
                font=font(16),
                fill="#bfcec6",
            )
            plate.paste(
                panel(image, np.array(ctx["eave"]["ring"]), reference, d["lines"]), (x, y + 54)
            )
    pen.text(
        (MARGIN, plate.height - 30),
        "The archived drawing is partial. A solid line without a matching dash needs a human check.",
        font=font(15),
        fill="#bdcec5",
    )
    plate.save(REPORT / "cambridge-comparison.jpg", quality=92, subsampling=0)


if __name__ == "__main__":
    render()

"""Draw the Sweetland review from the native registered captures and the actual scene response."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from .. import scene_registered_aerials
from ..roof_form_router import step_readers
from ..roof_terrace_evidence import RoofImage
from ..scene_roof_network import grid
from .check_intersecting_pitches import OUT
from .small_eave_returns import read, write
from .train_intersecting_pitches import WORK


def main():
    scene_id = "mooroolbark-50011498-17-118443-80412"
    marker = "a1622e674e939083"
    directory = Path("data/scenes") / scene_id
    scene = read(directory / "latest.json")
    response = read(WORK / "sweetland-live.json")
    base = read(Path("docs/mooroolbark-residential/eave-valley-contacts/sweetland.json"))
    basis, graph = response["outlineBasis"], response["modelRetrace"]
    assert basis["sha256"] == base["fieldworkEave"]["sha256"]
    assert graph["roofAttachments"] and base["withdrawn"]["id"] not in {
        q["id"] for q in graph["lines"]
    }
    roof = Polygon(basis["ring"])
    g = grid(scene)[1]
    with Image.open(directory / (scene["image_sha256"] + ".png")) as src:
        im = src.convert("RGB")
    captures = scene_registered_aerials.for_scene(Path("."), scene, im, roof, g)
    views = step_readers(RoofImage(im, roof, g), im, roof, g, captures)
    branches = [q for q in graph["visibleSeams"] if q.get("id", "").endswith("-wing-return")]
    assert branches
    side = next(
        c["observedSide"]
        for c in graph["valleyContactCheck"]["checks"]
        if c["decision"] == "withheld"
    )
    native_images = [captures["image"], *captures["views"]]
    assert len(views) >= 2
    origin, factor = np.asarray(captures["origin"]), captures["factor"]
    paths = [(np.array(branch["points"]) - origin) * factor for branch in branches]
    native_side = (np.array(side) - origin) * factor
    mid = np.mean(paths, axis=(0, 1))
    window = tuple(np.rint(np.r_[mid - [33, 30], mid + [33, 30]]).astype(int))
    ratio = 6
    width, height = 66 * ratio, 60 * ratio
    gap = 20
    board = Image.new("RGB", (width * 3 + 4 * gap, height + 154), "#f8f6ef")
    draw = ImageDraw.Draw(board)

    def font(size, bold=False):
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    def loc(points):
        return (np.array(points) - window[:2]) * ratio

    def stroke(d, points, colour, thick=3):
        a, b = loc(points)
        d.line([tuple(a), tuple(b)], fill="#173338", width=thick + 2)
        d.line([tuple(a), tuple(b)], fill=colour, width=thick)

    def dashed(d, points):
        a, b = loc(points)
        delta = b - a
        n = np.linalg.norm(delta)
        for s in range(0, int(n), 13):
            p = a + s * delta / n
            q = a + min(s + 8, n) * delta / n
            d.line([tuple(p), tuple(q)], fill="#472747", width=6)
            d.line([tuple(p), tuple(q)], fill="#ff96df", width=3)
        for x, y in (a, b):
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#faf4db", outline="#362435", width=2)

    draw.text((gap, 14), "21A Sweetland Road", fill="#173338", font=font(29, True))
    draw.text(
        (gap, 55),
        "Inside corner beside the driveway, where the smaller roof meets the main pitch.",
        fill="#364b49",
        font=font(18),
    )
    labels = ["Vicmap aerial", "Earlier drawing", "Short returns for review"]
    for i, title in enumerate(labels):
        x = gap + i * (width + gap)
        draw.text((x, 91), title, fill="#173338", font=font(19, True))
        pane = native_images[1].crop(window).resize((width, height), Image.Resampling.NEAREST)
        d = ImageDraw.Draw(pane)
        if i:
            stroke(d, native_side, "#f3d583", 2)
        if i == 2:
            for path in paths:
                dashed(d, path)
        board.paste(pane, (x, 121))
    draw.text(
        (gap, height + 130),
        "Gold follows the visible side. Dashed pink marks the short returns at the end of the smaller ridge.",
        fill="#364b49",
        font=font(15),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    board.save(OUT / "sweetland-short-return.png", optimize=True)
    write(
        OUT / "sweetland.json",
        dict(
            scene=scene_id,
            object=marker,
            nativeMetresPerPixel=g / factor,
            fieldworkEave=base["fieldworkEave"],
            removedDiagonalM=base["withdrawn"]["lengthM"],
            returnLengthsM=[
                round(float(np.linalg.norm(path[1] - path[0]) * g / factor), 3) for path in paths
            ],
            observed=branches,
            automaticValleys=sum(q["kind"] == "valley" for q in graph["lines"]),
            flatAttachmentM2=graph["roofAttachments"][0]["areaM2"],
            registeredViews=len(views),
        ),
    )


if __name__ == "__main__":
    main()

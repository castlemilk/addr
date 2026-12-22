"""Render original aerials and frozen review suggestions, then audit lighting on the signed local edit."""

from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from .. import evaluate_valleys as signed
from .. import query_small_eaves as live
from .. import shadow_valleys as light
from ..valley_path_ranking import samples
from . import shadow_valley_bench as bench
from .score_shadow_valleys import draws
from .shadow_registration_diagnostic import register
from .small_eave_returns import PICTURED, digest, read, write

SCH = "ID_F46D369C-2588-46F0-9A22-9CAAF2A18EF3"
STG = "ID_A9562C5C-5EEF-4646-8E3C-B85566B27BF9"
SURVEY = "#79f6ed"
PRED = "#ffbf50"


def board(path, columns, credit):
    width, height, pad = 270, 248, 12
    canvas = Image.new("RGB", (pad + len(columns) * (width + pad), height + 101), "#f8f6ef")
    pen = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=18)
    caption = ImageFont.load_default(size=14)
    for i, (name, im, bounds, lines, note) in enumerate(columns):
        tile = im.crop(bounds)
        scale = min(width / tile.width, height / tile.height)
        wh = np.rint(np.array(tile.size) * scale).astype(int)
        tile = tile.resize(tuple(wh), Image.Resampling.BICUBIC)
        ink = ImageDraw.Draw(tile)
        for line, color in lines:
            p = (np.asarray(line) - bounds[:2]) * wh / np.subtract(bounds[2:], bounds[:2])
            ink.line([tuple(a) for a in p], fill="#20303b", width=5)
            ink.line([tuple(a) for a in p], fill=color, width=2)
            for x, y in p:
                ink.ellipse((x - 2.6, y - 2.6, x + 2.6, y + 2.6), fill=color, outline="#20303b")
        x = pad + i * (pad + width)
        pen.text((x, 8), name, font=title, fill="#1d3739")
        canvas.paste(tile, (x + (width - tile.width) // 2, 39 + (height - tile.height) // 2))
        pen.text((x, height + 43), note, font=caption, fill="#283f42")
    pen.text((pad, height + 76), credit, font=caption, fill="#435355")
    canvas.save(path, quality=93)


def source_pair(row, photo):
    tile = row["tile"]
    spec = read(bench.REPORT / "sources.json")[tile]
    folder = Path(spec["folder"])
    tri = np.array(dict(read(folder / (tile + ".roofs.json")))[row["id"]])
    # Reproduce the source crop from its bounding box. No interior survey
    # geometry is passed to registration or used to locate landmarks.
    xy = tri.reshape(-1, 3)[:, :2]
    g = row["g"]
    lo = np.floor((np.array([xy[:, 0].min(), 1000 - xy[:, 1].max()]) - 5) / g)
    window = Window(*(lo * g * 10), *(np.array(photo.size) * g * 10))
    photos = []
    for key, root in [("primary", folder), ("second", bench.WORK / "second")]:
        file = root / (tile + ".tif")
        assert digest(file) == spec[key]["sha256"]
        with rasterio.open(file) as ds:
            arr = ds.read(
                (1, 2, 3),
                window=window,
                out_shape=(3, photo.height, photo.width),
                resampling=Resampling.average,
            )
        photos.append(Image.fromarray(np.moveaxis(arr, 0, 2)))
    np.testing.assert_array_equal(np.asarray(photos[0]), np.asarray(photo))
    return photos[1]


def swiss():
    row = next(r for r in bench.inputs("schaffhausen") if r["id"] == SCH)
    raw, _ = bench.photographs(bench.WORK / "schaffhausen", row)
    other = source_pair(row, raw)
    roof = bench.shell(read(bench.WORK / "schaffhausen" / "graphs" / (SCH + ".json")))
    _, alignment = register(raw, other, roof, row["g"])
    ref = read(bench.REPORT / "path-ranking" / "short-valleys.json")[0]
    assert ref["id"] == SCH
    old = draws("schaffhausen")["original"][SCH]
    baseline = [np.asarray(q["points"]) * 2 for q in old["v2"]["fixed"]]
    bounds = (0, 0, raw.width, raw.height)
    board(
        bench.OUT / "natural-shadow.jpg",
        [
            ("2025 aerial", raw, bounds, [], "The valley enters deep shade."),
            (
                "Earlier review",
                raw,
                bounds,
                [(p, PRED) for p in baseline],
                "Amber · 3.45 m suggested",
            ),
            (
                "Roof survey",
                raw,
                bounds,
                [(ref["surveyNativePixels"], SURVEY)],
                "Teal · 6.74 m measured",
            ),
            ("2022 aerial", other, bounds, [], "Clearer view, unaligned"),
        ],
        "Schaffhausen · SWISSIMAGE and swissBUILDINGS3D © swisstopo",
    )
    write(
        bench.OUT / "natural-shadow.json",
        dict(
            id=SCH,
            earlier=ref,
            registration=alignment,
            recordedPair=row["pair"],
            v2Batch=old["v2"]["fixed"],
            unrestrictedBatch=old["shadow"]["fixed"],
            releasedBatch=old["v2"]["fixed"],
            newIndividual=old["shadow"]["live"],
        ),
    )

    row = next(r for r in bench.inputs("stgallen") if r["id"] == STG)
    raw, views = bench.photographs(bench.WORK / "stgallen", row)
    roof = bench.shell(read(bench.WORK / "stgallen" / "graphs" / (STG + ".json")))
    changed, _ = bench.cast(raw, roof, row["g"], STG)
    result = draws("stgallen")["cast"][STG]
    assert result["swap"] and views and not result["v2"]["live"] and result["shadow"]["live"]
    bounds = tuple(
        np.r_[
            np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - 12),
            np.minimum(raw.size, np.ceil(roof.bounds[2:]).astype(int) + 12),
        ]
    )
    line = np.asarray(result["shadow"]["live"][0]["points"]) * 2
    surveyed = bench.refs("stgallen")[STG]["valleys"]
    prediction = np.asarray([*result["base"], result["shadow"]["live"][0]["points"]]) * 2 * row["g"]
    matches = signed.line_match_pairs(
        (np.asarray(surveyed) * row["g"]).tolist(), prediction.tolist()
    )
    marked = next(i for i, j in matches if j == len(result["base"]))
    from .check_other_flight import roof_inputs

    _, alternate, poly, graph = roof_inputs("stgallen", row)
    with live.bounded_solver():
        replay = live.missing_paths(
            changed, poly, 2 * row["g"], graph, [alternate], 2, (0, 0), guarded=True
        )
    assert replay["lightingReview"]["usedAlternate"] and len(replay["missingValleyPaths"]) == 1
    np.testing.assert_allclose(np.asarray(replay["missingValleyPaths"][0]["points"]) * 2, line)
    board(
        bench.OUT / "recovered-valley.jpg",
        [
            ("Shadow test", changed, bounds, [], "Shadow added to the 2022 photo"),
            ("Other capture", views[0], bounds, [], "Registered 2019 aerial"),
            ("New suggestion", changed, bounds, [(line, PRED)], "Amber · individual roof review"),
            (
                "Roof survey",
                changed,
                bounds,
                [(surveyed[marked], SURVEY)],
                "Teal · corresponding survey line",
            ),
        ],
        "St Gallen · The recovered line adds 3.12 m of surveyed coverage. Imagery and survey © swisstopo",
    )


def sweetland():
    frozen = bench.TMP / "mooroolbark-after.json"
    assert digest(frozen) == read(bench.OUT / "mooroolbark-after-seal.json")["choices"]
    accepted = read(frozen)[PICTURED]
    rc, scene, obj, marks, _, image = next(
        row for row in signed.human_cases(Path("data")) if row[2]["id"] == PICTURED
    )
    edits = read(Path("data/scenes") / scene["id"] / "review.json")
    record = next(r for r in edits["objects"] if r["id"] == rc["reviewObject"])["roof_line_edits"]
    reviewed = signed.reviewed_segments(record)
    assert not any(k == "valley" for k, _ in reviewed) and not record.get("checked")
    optics = {}
    g = signed.network.grid(scene)[1]
    _, source = live.blind(
        Path("."),
        scene,
        image,
        Polygon(obj["ring"], obj.get("holes") or []),
        g,
        stepped=True,
        optics=optics,
    )
    assert (
        source["tiles"] == accepted["eave"]["tiles"]
        and source["secondAerial"] == accepted["eave"]["secondAerial"]
    )
    photo, other = optics["image"], optics["views"][0]
    offset, factor = optics["origin"], optics["factor"]
    basis = accepted["outline"]
    roof = affine_transform(
        Polygon(basis["ring"], basis.get("holes") or []),
        [factor, 0, 0, factor, -offset[0] * factor, -offset[1] * factor],
    )
    truth = [p for typ, p in marks if typ == "valley"]
    world = np.asarray(scene["pixel_to_meters"])
    predicted = signed.valleys(
        accepted["lines"] + [{**q, "kind": "valley"} for q in accepted["proposals"]], world
    )
    matched = {i for i, _ in signed.line_match_pairs(truth, predicted)}
    inv = np.linalg.inv(np.c_[world, [0, 0, 1]])
    lines = [
        (np.c_[line, [1, 1]] @ inv)[:, :2] * factor - np.array(offset) * factor for line in truth
    ]
    stations = np.asarray(
        [p[:1] + (p[1:] - p[:1]) * np.linspace(0.02, 0.98, 25)[:, None] for p in lines]
    )
    lighting = []
    mask = light.roof_pixels((photo.height, photo.width), roof, np.zeros(2))
    for im in (photo, other):
        gray = light.luminance(np.asarray(im))
        cutoff = min(80.0, 0.5 * np.percentile(gray[mask], 80))
        smoothed = cv2.GaussianBlur(gray, (0, 0), max(0.6, 0.14 / (g / factor)))
        lighting.append((samples(smoothed, stations) < cutoff).mean(1))
    b = tuple(
        np.r_[
            np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - 15),
            np.minimum(photo.size, np.ceil(roof.bounds[2:]).astype(int) + 15),
        ]
    )
    board(
        bench.OUT / "sweetland-valleys.jpg",
        [
            ("Primary aerial", photo, b, [], "Google · aligned finer aerial"),
            ("Second aerial", other, b, [], "Vicmap · registered to the primary"),
            (
                "Saved valley layer",
                photo,
                b,
                [(p, SURVEY if i in matched else PRED) for i, p in enumerate(lines)],
                "Amber · five inherited lines",
            ),
        ],
        "21A Sweetland Road · The partial review changed four hips. All five saved valleys came from the earlier drawing.",
    )
    write(
        bench.OUT / "sweetland-lighting.json",
        dict(
            id=PICTURED,
            lighting=accepted["lighting"],
            stationsPerLine=25,
            changedValleys=sum(k == "valley" for k, _ in reviewed),
            changedHips=sum(k == "hip" for k, _ in reviewed),
            measure="Share of samples under half the 80th-percentile roof brightness, capped at 80 of 255; 0.14 m smoothing.",
            valleys=[
                dict(matched=i in matched, primaryLowShare=a, otherLowShare=b)
                for i, (a, b) in enumerate(zip(*lighting, strict=True))
            ],
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("swiss", "sweetland"))
    if parser.parse_args().panel == "swiss":
        swiss()
    else:
        sweetland()

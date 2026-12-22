"""Reserve whole Swiss survey areas before the endpoint experiment opens any internal folds."""

from pathlib import Path

from . import roof_wing_roster as source
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/valley-endpoint-drawing-v34")
WORK = Path(".run/valley-endpoint-drawing-v34")
# Two different sheets, with a label-independent per-tile cap to include simple roofs.
AREAS = {
    "south": (
        "1166-44",
        ("2599-1195", "2600-1195", "2601-1195", "2599-1196", "2600-1196", "2601-1196"),
    ),
    "north": (
        "1166-22",
        ("2599-1203", "2600-1203", "2601-1203", "2599-1204", "2600-1204", "2601-1204"),
    ),
}


def files(area):
    return WORK / area, OUT / (area + "-source.json"), OUT / (area + "-inputs.json.gz")


def reserve(area):
    # reserve_swiss temporarily binds the source manifest in its process.
    sheet, tiles = AREAS[area]
    folder, manifest, shapes = files(area)
    source.reserve_swiss(
        folder=folder,
        manifest=manifest,
        shapes=shapes,
        tiles=tiles,
        sheet=sheet,
        per_tile=100,
        seed="endpoint-field-v34/" + area + "/",
    )


def frames(area, tile):
    folder, manifest, shapes = files(area)
    yield from source.frames("Bern", tile, folder=folder, manifest=manifest, swiss_shapes=shapes)


def roster():
    return {r["id"] for area in AREAS for rows in saved(files(area)[2]).values() for r in rows}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(2) as pool:
        list(pool.map(reserve, AREAS))

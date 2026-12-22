"""Reserve different aerial tiles to confirm the production face and fold selection."""

import argparse
import os
from functools import partial

from ..scene_training import atomic_json
from . import roof_faces_roster as previous

source = previous.source
OUT = previous.OUT.parent / "roof-faces-v32.1"
WORK = previous.WORK.parent / "roof-faces-v32.1"
FOLDER = WORK / "bern"
BERN, SWISS_IDS, MANIFEST, SHAPES, LATE = (
    OUT / s
    for s in (
        "bern.json",
        "bern-roofs.json",
        "christchurch.json",
        "footprints.json.gz",
        "verification-flight.json",
    )
)
TILES = ("2593-1201", "2594-1200", "2594-1201")
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    template = source.read(previous.BERN)
    used = {
        k
        for p in [
            previous.BERN,
            previous.prior.BERN,
            previous.prior.swiss_prior.BERN,
            *previous.prior.swiss_prior.swiss.MANIFEST.parent.glob("bern-2021*.json"),
        ]
        for k in source.read(p)["tiles"]
    }
    if used.intersection(TILES):
        raise ValueError("Swiss confirmation overlaps prior imagery")
    key, spec = next(iter(template["tiles"].items()))
    if not BERN.is_file():
        atomic_json(
            BERN,
            {
                **template,
                "tiles": {
                    t: {
                        **previous.prior.swiss_prior.swiss.asset(spec["url"].replace(key, t)),
                        "split": "confirmation",
                    }
                    for t in TILES
                },
            },
        )
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not (FOLDER / "bern.citygml.zip").is_file():
        os.link(previous.FOLDER / "bern.citygml.zip", FOLDER / "bern.citygml.zip")
    survey = previous.prior.swiss_prior.swiss.survey
    orig = survey.MANIFEST
    try:
        survey.MANIFEST = BERN
        survey.sources(FOLDER, fetch=True)
        survey.ensure_partitions(FOLDER)
    finally:
        survey.MANIFEST = orig
    sets = {}
    for t, s in source.read(BERN)["tiles"].items():
        ids = [str(uid) for uid, *_ in previous.prior.swiss_prior.registered_roofs(FOLDER, t, s)]
        sets[t] = sorted(
            ids,
            key=lambda uid: previous.prior.swiss_prior.training.old.stable(
                ("face-confirmation", uid)
            ),
        )[:75]
    card = dict(source=source.digest(BERN), tiles=sets)
    if SWISS_IDS.exists() and source.read(SWISS_IDS) != card:
        raise ValueError("Swiss footprints changed")
    atomic_json(SWISS_IDS, card)
    print("Reserved different Swiss roofs", {k: len(v) for k, v in sets.items()}, flush=True)
    reserve_nz()


def reserve_nz(
    *, manifest=MANIFEST, shapes=SHAPES, extra_history=(), seed="confirmed-segments/", per_group=10
):
    if manifest.exists():
        return
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    from .prepare_parallel_folds import compressed, saved

    arch = source.parent.old
    earlier = (*previous.PRIOR, previous.SHAPES, *extra_history)
    records = [
        r
        for ds in (*arch.previous.PRIOR, arch.previous, arch, source.parent)
        for r in saved(ds.SHAPES)
    ]
    records.extend(r for path in earlier for r in saved(path))
    history = unary_union(
        [arch.src.prior.source.prior_extent(), *(box(*r["bounds"]) for r in records)]
    )
    excluded = history.buffer(250)
    covered = unary_union(
        [
            box(*s["bounds"])
            for s in source.read(arch.src.prior.heights.HEIGHTS)["assets"]
            if s["role"] == "dsm"
        ]
    )
    original = source.source
    used = {r["tile"] for r in records} | {
        p.name for p in (original.nz.IMAGERY / "tiles").glob("*.tiff")
    }
    ids = {r["id"] for r in records} | arch.previous.prior_weight_ids()
    origins = {}
    for path in sorted(original.TILES.glob("*.tiff")):
        sheet = path.stem.split("_")[0]
        if sheet not in origins:
            with rasterio.open(path) as ds:
                origins[sheet] = original.teacher_sources.sheet_origin_from_tile(
                    path.stem, ds.bounds.left, ds.bounds.top
                )
    targets = {"reentrant": per_group, "rectangular": per_group}
    chosen = []
    windows = []
    tiles = set()
    for path in sorted(
        (original.src.WORK / "footprint-inventory").glob("*.json.gz"),
        key=lambda p: source.parent.order(seed + p.name),
    ):
        name = path.name.split(".")[0]
        tile = name + ".tiff"
        if tile in used or name.split("_")[0] not in origins:
            continue
        area = box(*original.teacher_sources.tile_bounds(name, origins))
        if not covered.intersects(area) or excluded.covers(area):
            continue
        tr = from_origin(area.bounds[0], area.bounds[3], 0.075, 0.075)
        grid = SimpleNamespace(
            transform=tr,
            res=(0.075, 0.075),
            window_bounds=partial(rasterio.windows.bounds, transform=tr),
        )
        count = 0
        for uid, geom in sorted(saved(path), key=lambda r: source.parent.order(str(r[0]))):
            roof = shape(geom)
            if (
                uid in ids
                or roof.geom_type != "Polygon"
                or not roof.is_valid
                or roof.interiors
                or not 75 <= roof.area <= 540
                or not area.covers(roof)
                or excluded.intersects(roof)
            ):
                continue
            group = source.stratum(roof)
            if not targets.get(group):
                continue
            row = arch.previous.crop_row(uid, geom, tile, grid)
            win = box(*row["bounds"])
            if (
                excluded.intersects(win)
                or not area.covers(win)
                or not covered.covers(win.buffer(3))
                or any(win.intersects(w) for w in windows)
            ):
                continue
            windows.append(win)
            chosen.append(dict(row, stratum=group))
            targets[group] -= 1
            tiles.add(name)
            ids.add(uid)
            count += 1
            if count == 3 or not sum(targets.values()):
                break
        if not sum(targets.values()):
            break
    if sum(targets.values()):
        raise ValueError(f"Missing eligible roofs {targets}")
    with ThreadPoolExecutor(8) as ex:
        imagery = {p.name: h for p, h in ex.map(original.download, sorted(tiles))}
    compressed(shapes, sorted(chosen, key=lambda r: r["id"]))
    atomic_json(
        manifest,
        dict(
            shapes=source.digest(shapes),
            previous=source.digest(source.parent.MANIFEST),
            excludedShapes=[source.digest(p) for p in earlier],
            imagery=imagery,
            clearanceM=round(min(w.distance(history) for w in windows), 3),
        ),
    )
    print("Reserved", len(chosen), "Christchurch roofs", flush=True)


def later():
    sealed = source.read(OUT / "drawing-seal.json")
    if sealed["drawings"] != source.digest(OUT / "drawings.json.gz") or sealed[
        "nz"
    ] != source.digest(MANIFEST):
        raise ValueError("Freeze the release graphs before reading laser evidence")
    return source.parent.old.src.last.verification.prepare(
        8, rows=list(roster()[1].values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve", "later"))
    (reserve if cli.parse_args().stage == "reserve" else later)()

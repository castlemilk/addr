"""Reserve two survey areas by footprint for testing roof-wing channels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from ..scene_training import atomic_json
from . import roof_shape_valley_roster as prior
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/roof-wing-channels-v48")
WORK = Path(".run/roof-wing-channels-v48")
base = prior.previous
SHEETS = {
    name: base.roster.registry.registry.Sheet(
        code, tuple(f"{x}-{y}" for x in xs for y in (1194, 1195, 1196)), OUT / name, WORK / name
    )
    for name, code, xs in (
        ("wing-west", "1168-34", (2625, 2626, 2627)),
        ("wing-east", "1168-43", (2629, 2630, 2631)),
    )
}


@contextmanager
def registered():
    with prior.register(), patch.dict(base.roster.SHEETS, SHEETS):
        yield


def tiles(cfg):
    return [t for t, rows in saved(cfg.out / "footprints.json.gz").items() if rows]


def reserve():
    occupied = {r["id"] for r in saved(prior.OUT / "drawings.json.gz")}
    fit = json.loads((prior.OUT / "training.json").read_bytes())
    occupied.update(fit["trainingIds"] + fit["calibrationIds"])
    for name, cfg in SHEETS.items():
        if not (cfg.out / "footprints.json.gz").is_file():
            with registered(), patch.dict(base.roster.registry.PANELS, SHEETS):
                base.roster.registry.setup(name, "reserve")
        ids = [r["id"] for rs in saved(cfg.out / "footprints.json.gz").values() for r in rs]
        if not ids or len(ids) != len(set(ids)) or set(ids) & occupied:
            raise ValueError("Repeated or empty evaluation area")
        occupied.update(ids)
        with ThreadPoolExecutor(4) as executor:
            sources = dict(executor.map(base.data.laser.acquire, tiles(cfg)))
        atomic_json(
            cfg.out / "height-sources.json",
            dict(product="swissSURFACE3D Raster", crs="EPSG:2056", tiles=sources),
        )
        print(name, len(ids), "reserved footprints", flush=True)


def baseline(job):
    with registered():
        base.baseline(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "baseline"))
    if p.parse_args().stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(5, initializer=base.data.init) as pool:
            list(pool.map(baseline, [(a, t) for a, s in SHEETS.items() for t in tiles(s)]))

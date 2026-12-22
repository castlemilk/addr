"""Reserve fresh survey areas by footprint before accessing reference roof folds."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import evaluate_roof_fold_release as prior
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/roof-shapes-v47")
WORK = Path(".run/roof-shapes-v47")
registry = prior.trial.roster
SHEETS = {
    name: registry.registry.Sheet(
        code, tuple(f"{x}-{y}" for x in xs for y in ys), OUT / name, WORK / name
    )
    for name, code, xs, ys in (
        ("shape-east", "1168-41", (2629, 2630, 2631), (1197, 1198, 1199)),
        ("shape-south", "1168-33", (2620, 2621, 2622), (1194, 1195, 1196)),
    )
}


@contextmanager
def area(name):
    with prior.confirm.sheet(), patch.dict(registry.PANELS, SHEETS), registry.area(name) as key:
        yield key


def reserve(name):
    cfg = SHEETS[name]
    if not (cfg.out / "footprints.json.gz").is_file():
        with patch.dict(registry.PANELS, SHEETS):
            registry.setup(name, "reserve")
    before = {r["id"] for r in saved(prior.OUT / "drawings.json.gz")}
    fit = json.loads((prior.trial.OUT / "training.json").read_bytes())
    before.update(fit["trainingIds"] + fit["calibrationIds"])
    for panel, spec in SHEETS.items():
        if panel != name and (spec.out / "footprints.json.gz").exists():
            before.update(
                r["id"] for rs in saved(spec.out / "footprints.json.gz").values() for r in rs
            )
    ids = [r["id"] for rs in saved(cfg.out / "footprints.json.gz").values() for r in rs]
    if not ids or before.intersection(ids) or len(ids) != len(set(ids)):
        raise ValueError("Independent shape evaluation overlaps earlier buildings")
    with patch.dict(registry.PANELS, SHEETS):
        registry.setup(name, "heights")
    print(name, len(ids), "independent inputs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=SHEETS)
    reserve(p.parse_args().panel)

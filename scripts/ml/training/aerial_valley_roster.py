"""Reserve geographically separate aerial-only test areas by footprint."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import evaluate_confirmed_wing_channels as previous
from .prepare_parallel_folds import compressed, saved

ROOT = Path("docs/mooroolbark-residential/aerial-valleys-v49")
WORK = Path(".run/aerial-valleys-v49")
base = previous.base
SHEETS = {
    name: base.roster.registry.registry.Sheet(
        code,
        tuple(f"{i}-{j}" for i in range(x, x + 3) for j in range(y, y + 3)),
        ROOT / name,
        WORK / name,
    )
    for name, code, x, y in (
        ("southwest", "1166-31", 2585, 1197),
        ("northwest", "1166-12", 2590, 1203),
        ("confirmation", "1166-11", 2585, 1203),
    )
}


@contextmanager
def area(panel):
    with (
        previous.roster.registered(),
        patch.dict(base.roster.SHEETS, SHEETS),
        base.roster.area(panel) as key,
    ):
        yield key


def reserve():
    known = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    train = json.loads((previous.first.OUT / "training.json").read_bytes())
    known.update(train["trainingIds"] + train["calibrationIds"])
    for name, cfg in SHEETS.items():
        with patch.dict(base.roster.registry.PANELS, SHEETS):
            if not (cfg.out / "footprints.json.gz").is_file():
                base.roster.registry.setup(name, "reserve")
        ids = [r["id"] for rs in saved(cfg.out / "footprints.json.gz").values() for r in rs]
        if not ids or known.intersection(ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Overlapping or empty test area {name}")
        known.update(ids)
        print(name, len(ids), "reserved by footprint", flush=True)


def jobs():
    return [
        (k, t)
        for k, s in SHEETS.items()
        for t, rows in saved(s.out / "footprints.json.gz").items()
        if rows
    ]


def baseline(job):
    a, t = job
    dst = WORK / f"baseline-{a}-{t}.json.gz"
    sha = previous.model.DIGEST(previous.model.CARD)
    if dst.exists() and saved(dst)["checkpoint"] == sha:
        return
    with area(a) as key:
        out = [
            dict(
                id=uid,
                g=g,
                panel=a,
                tile=t,
                input=base.trial.reference.old.run.batch.fingerprint(im, roof, g),
                graph=base.trial.compact(previous.model.predict(im, roof, g)),
            )
            for uid, im, roof, g in base.trial.frames.frames(key, t)
        ]
    if {r["id"] for r in out} != {r["id"] for r in saved(SHEETS[a].out / "footprints.json.gz")[t]}:
        raise ValueError("Missing registered photo or baseline")
    compressed(dst, dict(checkpoint=sha, rows=out))
    print(a, t, len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "baseline"))
    if p.parse_args().stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(5, initializer=base.data.init) as pool:
            list(pool.map(baseline, jobs()))

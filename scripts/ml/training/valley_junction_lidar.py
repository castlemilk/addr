"""Build independent LiDAR teaching examples and reserve unused test buildings before fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import valley_branches, valley_junctions
from ..scene_training import atomic_json
from . import heldout_linz_branches as linz
from . import train_fold_retrace as nz
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching
from .train_valley_junctions import WORK

RESERVE = valley_branches.WEIGHTS.with_name("christchurch-junction-confirmation.json")


def reserve():
    prior = nz.jobs_for(WORK, 55)
    larger = nz.jobs_for(WORK, 110)
    seen = set().union(*(ids for _, _, ids, _ in prior))
    frozen = {}
    for key, split, ids, _ in larger:
        if split == "test":
            extra = sorted(ids - seen)
            seen.update(extra)
            frozen[key] = extra
    atomic_json(RESERVE, frozen)


def prepare(job):
    key, split, _, _ = job
    if split not in ("train", "val"):
        raise ValueError("Development sources only")
    features, positives, usable, lines, truth, ranges = [], [], [], [], [], []
    ix = nr = 0
    for photo, roof, g, mask, offset, height, ground, refs, _ in linz.reference_roofs(job):
        pts, x, _ = valley_junctions.measurements(photo, roof, g)
        if len(pts):
            features.append(x)
        world = pts * g
        positive = matching(refs, world).any(axis=0)
        cls = (
            nz.height_labels(pts, mask, offset, g, height, ground) if len(pts) else np.empty(0, int)
        )
        # Unknown terrain and additional, unenumerated troughs are never negative training examples.
        usable.extend(positive | np.isin(cls, (0, 1, 2)))
        positives.extend(positive)
        lines.extend(world)
        truth.extend(refs)
        ranges.append((ix, ix + len(pts), nr, nr + len(refs)))
        ix += len(pts)
        nr += len(refs)
    save_arrays(
        WORK / ("junctions-" + key + ".npz"),
        x=np.concatenate(features),
        y=np.array(positives),
        usable=np.array(usable),
        points=np.asarray(lines).reshape(-1, 2, 2),
        refs=np.asarray(truth).reshape(-1, 2, 2),
        ranges=np.asarray(ranges),
    )
    print(split, key, len(ranges), sum(positives), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reserve", "prepare"))
    if parser.parse_args().stage == "reserve":
        reserve()
    else:
        jobs = [j for j in nz.jobs_for(WORK, 55) if j[1] != "test"]
        with ProcessPoolExecutor(max_workers=8) as pool:
            list(pool.map(prepare, jobs))

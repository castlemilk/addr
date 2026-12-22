"""Prepare labelled eave-to-junction candidates and verify disjoint development splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import first_valley_junctions as model
from . import first_valley_sources as data
from .first_valley_replay import evaluation
from .terrace_rim_learning import reference_pairs
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import endpoint_gaps
from .validate_valley_geographies import digest, read


def source(row, split):
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    if split == "calibration":
        file = data.WORK / "graphs" / split / (row["id"] + ".json")
        graph = read(file).get("graph")
        if graph is None:
            return None
        if not model.eligible(graph, roof, row["metresPerPixel"]):
            return None
        roof = model.active(roof, graph)
    return roof


def bank(task):
    split, row = task
    g = row["metresPerPixel"]
    roof = source(row, split)
    if roof is None:
        return
    img = Path(row["image"]["path"])
    if digest(img) != row["image"]["sha256"]:
        raise ValueError("Source photograph has changed")
    with Image.open(img) as im:
        photo = im.convert("RGB")
        paths, x, through = model.observe(photo, roof, g)
        if split == "calibration":
            from ..parallel_roof_bays import observe as observe_bays

            bay, bf = observe_bays(photo, roof, g)
            extra = dict(bay=bay, bf=bf)
        else:
            extra = {}
    ref = (
        np.asarray([v["points"] for v in row["internalLines"] if v["kind"] == "valley"]).reshape(
            -1, 2, 2
        )
        * g
    )
    matches = reference_pairs(paths, ref)
    distance = endpoint_gaps(paths, ref)
    preferred = (
        np.where(matches, np.exp(-0.5 * (distance / 0.75) ** 2), 0).max(1)
        if len(ref)
        else np.zeros(len(paths))
    )
    # Distinguish having a matched overlap from stopping precisely at both junctions.
    y = np.column_stack((matches.any(1), preferred)).astype("f4")
    folder = data.WORK / "bank" / split
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / (row["id"] + ".npz"), x=x, p=paths, y=y, through=through, truth=ref, **extra
    )


def split_rosters():
    groups = {k: data.population(k) for k in ("train", "calibration")}
    held = [r for r, _ in evaluation()]

    def fields(rs):
        return (
            {r["id"].removeprefix("edit-") for r in rs},
            {r.get("spatialGroup", r.get("tile")) for r in rs},
            {r["image"]["sha256"] for r in rs},
        )

    sets = [fields(groups[k]) for k in ("train", "calibration")] + [fields(held)]
    for i in range(len(sets)):
        for j in range(i):
            if any(a & b for a, b in zip(sets[i], sets[j], strict=True)):
                raise ValueError("Building, photograph or tile reused between splits")
    return groups


def collect(split, workers):
    rs = split_rosters()[split]
    with ProcessPoolExecutor(workers, initializer=initialise_runtime) as pool:
        for i, _ in enumerate(pool.map(bank, ((split, r) for r in rs)), 1):
            if i % 250 == 0:
                print(split, i, flush=True)
    print(split, len(rs), "finished", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "calibration"])
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    initialise_runtime()
    collect(a.stage, a.workers)

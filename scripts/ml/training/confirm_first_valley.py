"""A further hash-selected set of roofs, outside the named 400, from the same survey regions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import first_valley_junctions as model
from . import first_valley_replay as replay
from . import first_valley_sources as data
from . import score_wider_valleys as judge
from . import wider_valley_sources as sources
from .flat_square_layouts import surveyed
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import CITIES, digest, read, write

ROOT = data.WORK / "confirmation"


def acquire(city):
    prior = sources.WORK / city
    spec = read(prior / "source.json")
    folder = ROOT / city
    folder.mkdir(exist_ok=True, parents=True)
    for name in (
        "bern.citygml.zip",
        "survey-partitions.json",
        spec["tile"] + ".tif",
        spec["tile"] + ".roofs.json",
    ):
        if not (folder / name).exists():
            (folder / name).symlink_to((prior / name).resolve())
    # Prior roofs are skipped during sampling. All evidence for selection is the roof outline.
    original = read(prior / "inputs.json")
    blocked = {r["id"] for r in original}
    real_read = sources.read

    def without_previous(file):
        records = real_read(file)
        return (
            [r for r in records if r[0] not in blocked]
            if file.name.endswith(".roofs.json")
            else records
        )

    with patch.object(sources, "WORK", ROOT), patch.object(sources, "read", without_previous):
        sources.prepare((spec, 16, "independent-first-valley-64-before-role-confirmation", False))
    rows = read(folder / "inputs.json")
    if len(rows) != 16 or {r["id"] for r in rows} & blocked:
        raise ValueError("Confirmation sample overlaps")
    return rows


def parent(row):
    return replay.baseline((row, None, "confirmation"))


def check(row):
    uid = row["id"]
    graph = read(data.WORK / "graphs/confirmation" / (uid + ".json"))["graph"]
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    photo = Path(row["image"]["path"])
    if digest(photo) != row["image"]["sha256"]:
        raise ValueError("Confirmation photograph changed")
    with Image.open(photo) as img:
        after = model.revise(graph, img.convert("RGB"), roof, g)

    def keep(q):
        return [(np.asarray(v["points"]) * g).tolist() for v in q["lines"] if v["kind"] == "valley"]

    return dict(id=uid, g=g, region=row["region"], before=keep(graph), after=keep(after))


def run(stage):
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        if stage == "prepare":
            rows = [r for batch in pool.map(acquire, CITIES) for r in batch]
            write(ROOT / "roster.json", rows)
            list(pool.map(parent, rows))
        else:
            rs = list(pool.map(check, read(ROOT / "roster.json")))
            write(ROOT / "drawings.json", rs)
            sealed = digest(ROOT / "drawings.json")
            totals = {
                arm: dict(misses=0, false=0, coveredM=0.0, markedM=0.0, marks=0)
                for arm in ("before", "after")
            }
            for r in read(ROOT / "drawings.json"):
                refs, _, _, _ = surveyed(r, ROOT / r["region"])
                for arm in totals:
                    score = judge.score(refs, r[arm], True)
                    for k in totals[arm]:
                        totals[arm][k] += score[k]
            from .validate_first_valley import inference_fingerprints

            result = dict(
                inference=inference_fingerprints(),
                roofs=len(rs),
                **totals,
                seal=sealed,
                model=digest(model.MODEL.with_suffix(".json")),
            )
            write(data.OUT / "confirmation.json", result)
            print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "score"))
    run(p.parse_args().stage)

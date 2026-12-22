"""Capture registered aerial predictions independently from fitting and survey scoring."""

import argparse
import os
import sys
from functools import lru_cache
from json import JSONDecodeError
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .. import pitch_junction_evidence as previous
from .. import valley_endpoint_choice as model
from . import bench_pitch_junctions as old
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .common import write_json_atomic
from .endpoint_choice_data import OUT, WORK, previous_drawing
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write


def fresh():
    return list(read(OUT / "enrollment.json")["groups"])


def fitting():
    ids = set(read(OUT / "fit-splits.json")["ranker"])
    jobs = [(g, r) for g, r in bench.jobs(["fit", "rankfit"]) if r["id"] in ids]
    assert len(jobs) == len(ids)
    return jobs


def destination(stage, group, uid, ext="json"):
    return WORK / stage / group / (uid + "." + ext)


def parent(job):
    group, row = job
    cv2.setNumThreads(1)
    uid = row["id"]
    dest = destination("parents", group, uid)
    oldpath = old.WORK / (group + "-verified.json")
    if oldpath.is_file() and group in [*bench.FRESH, *old.fresh()]:
        record = sealed_parent(group)[uid]
        path = old.WORK / "verified-candidates" / group / (uid + ".json")
        assert digest(path) == record["pool"]
        return {**record, "pool": read(path)}
    graph = aerial.WORK / group / "graphs" / (uid + ".json")
    basis = dict(
        photo=row["photo"],
        eave=digest(graph),
        paired=row.get("pair"),
        parentModel=digest(previous.CARD),
        core=digest(bench.WORK / "before" / group / (uid + ".json")),
    )
    if dest.is_file():
        try:
            record = read(dest)
        except JSONDecodeError:
            record = {}
        if all(record.get(key) == value for key, value in basis.items()):
            return record
    _, _, _, lines, review, pool = previous_drawing(group, row)
    record = dict(**basis, lines=lines, review=review, pool=pool)
    write_json_atomic(dest, record)
    return record


@lru_cache(maxsize=8)
def sealed_parent(group):
    path = old.WORK / (group + "-verified.json")
    seal = read(old.OUT / (group + "-verified-seal.json"))
    assert seal["model"] == digest(previous.CARD) and seal["predictions"] == digest(path)
    return read(path)


def cache_parent(job):
    row = parent(job)
    return len(row["pool"])


def parents():
    for title, jobs in [
        ("ranker", fitting()),
        ("calibration", bench.jobs(["calibrate"])),
        ("fresh", bench.jobs(fresh())),
    ]:
        n = bench.parallel(cache_parent, jobs)
        print(title, len(jobs), sum(n), flush=True)


@lru_cache(maxsize=1)
def nets():
    tr = read(OUT / "training.json")
    return tuple(
        model.field._session(WORK / f, tr[k])
        for f, k in (("encoder.onnx", "encoder"), ("pairs.onnx", "pairs"))
    )


def capture(job):
    group, row = job
    cv2.setNumThreads(1)
    uid = row["id"]
    path = destination("features", group, uid, "npz")
    # Explicit capture always re-observes the aerial with the registered weights.
    # A previous experiment cannot carry an old feature vector into a new seal.
    p = parent(job)
    folder = aerial.WORK / group
    eave = folder / "graphs" / (uid + ".json")
    assert digest(eave) == p["eave"] and p["photo"] == row["photo"]
    image, views = aerial.photographs(folder, row)
    xy, x = model.observation(
        *nets(), image, views, shell(read(eave)), row["g"], p["lines"], p["review"], p["pool"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            np.savez_compressed(f, xy=xy, x=x)
            f.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return digest(path)


def capture_sets(which):
    groups = {
        "dev": [("ranker", fitting()), ("calibrate", bench.jobs(["calibrate"]))],
        "test": [(g, bench.jobs([g])) for g in fresh()],
        "repeat": [(g, bench.jobs([g])) for g in [*old.fresh(), *bench.FRESH]],
    }
    for title, jobs in groups[which]:
        weights = read(OUT / "training.json")
        paths = bench.parallel(capture, jobs)
        write(
            OUT / (title + "-features.json"),
            dict(
                encoder=weights["encoder"],
                pairs=weights["pairs"],
                items={r["id"]: d for (_, r), d in zip(jobs, paths, strict=True)},
            ),
        )
        print(title, len(jobs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("parents", "dev", "test", "repeat"))
    stage = cli.parse_args().stage
    if stage == "parents":
        parents()
    else:
        capture_sets(stage)
    sys.stdout.flush()
    if sys.platform == "darwin":
        os._exit(0)

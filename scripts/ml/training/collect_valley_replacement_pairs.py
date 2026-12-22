"""Build training comparisons between a drawn valley and its proposed replacement."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import valley_endpoint_field as field
from .. import valley_endpoint_release as release
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..scene_training import atomic_json
from . import train_valley_endpoint_field as train
from .prepare_parallel_folds import compressed, saved

OUT = train.OUT.parent / "valley-endpoint-junctions-v34.2"


def quality(truth, graph, g):
    lines = [q for q in graph["lines"] if q["kind"] == "valley"]
    points = [(np.array(q["points"]) * g).tolist() for q in lines]
    assignments = dict(train.dev.prior.old.human.line_match_pairs(truth, points))
    return set(assignments), coverage(truth, points)["human"]["matchedM"]


def compare(original, rule, options, roof, g, truth):
    lines = {q["id"]: q for q in original["lines"]}
    matched, metres = quality(truth, original, g)
    pairs = {}
    for q in options:
        drawing = field.apply(original, roof, g, [q], rule)
        after = {line["id"]: line for line in drawing["lines"]}
        removed = lines.keys() - after.keys()
        added = after.keys() - lines.keys()
        if not removed:
            continue
        if len(removed) != 1 or len(added) != 1:
            raise ValueError("Replacement does not have one predecessor and one successor")
        old, new = lines[next(iter(removed))], after[next(iter(added))]
        key = old["id"], tuple(sorted(tuple(np.round(p, 4)) for p in new["points"]))
        if key in pairs:
            continue
        current, length = quality(truth, drawing, g)
        lost, gained = matched - current, current - matched
        delta = round(length - metres, 4)
        # Keep competing-label swaps and line-count/length tradeoffs explicit.
        if lost and gained or gained and delta < -0.5 or lost and delta > 0.5:
            label = "tradeoff"
        elif lost or (not gained and delta < -0.5):
            label = "keep original"
        elif gained or delta > 0.5:
            label = "use replacement"
        else:
            label = "indistinguishable"
        pairs[key] = dict(
            previousId=old["id"],
            previous=old["points"],
            replacement=new["points"],
            gained=sorted(gained),
            lost=sorted(lost),
            coveredDeltaM=delta,
            label=label,
        )
    return list(pairs.values())


def collect(job):
    split, (tile, area), part = job
    if split != "train":
        raise ValueError("Only the geographic training split can produce replacement labels")
    read = train.dev.prior.old.read
    roster = set(read(train.OUT / "training.json")["trainRoofs"]) | set(
        read(train.OUT / "calibration.json")["trainRoofs"]
    )
    rule = dict(minimum=0.0, limit=1, snapM=0.45, replaceOpen=True)
    rows = []
    with (
        np.load(train.study.WORK / ("routes-without-" + tile + ".npz")) as f,
        np.load(train.study.WORK / ("eave-without-" + tile + ".npz")) as e,
    ):
        route, eave = dict(f), dict(e)
    for uid, image, roof, g, refs, _ in train.dev.development((tile, area), split, part):
        if uid not in roster:
            continue
        base, key = train.batch.previous(uid, image, roof, g)
        truth = (np.array(refs["valley"]).reshape(-1, 2, 2) * g).tolist()
        pairs = []
        if any(line["kind"] == "valley" and not line.get("faces") for line in base["lines"]):
            opts = release.options(image, roof, g, base, eave, route)
            pairs = compare(base, rule, opts, roof, g, truth)
        rows.append(
            dict(id=uid, tile=tile, input=key, metresPerPixel=g, surveyValleysM=truth, pairs=pairs)
        )
    return rows


def write(workers):
    read = train.dev.prior.old.read
    excluded = set(train.study.roster()) | set(
        read(train.OUT / "calibration.json")["validationRoofs"]
    )
    excluded.update(r["id"] for group in saved(OUT / "east-inputs.json.gz").values() for r in group)
    with ProcessPoolExecutor(workers, initializer=train.dev.init) as pool:
        rows = [r for group in pool.map(collect, train.parts("train")) for r in group]
    ids = {r["id"] for r in rows}
    expected = set(read(train.OUT / "training.json")["trainRoofs"]) | set(
        read(train.OUT / "calibration.json")["trainRoofs"]
    )
    if ids != expected or len(ids) != len(rows) or ids & excluded:
        raise ValueError("Unexpected, reused or absent training roof")
    dest = OUT / "training-replacement-pairs.json.gz"
    if dest.exists() and saved(dest) != rows:
        raise ValueError("The source training comparison has changed")
    if not dest.exists():
        compressed(dest, rows)
    outcomes = Counter(q["label"] for r in rows for q in r["pairs"])
    atomic_json(
        OUT / "replacement-training-summary.json",
        dict(
            split="train",
            roofsScanned=len(rows),
            roofsWithReplacement=sum(bool(r["pairs"]) for r in rows),
            tiles=sorted({r["tile"] for r in rows}),
            pairs=sum(outcomes.values()),
            outcomes=dict(outcomes),
            originalMatchesLost=sum(bool(q["lost"]) for r in rows for q in r["pairs"]),
            separations="Each roof's two endpoint heads were fitted on the four other training tiles.",
            candidateModel=field.VERSION,
            baseline=field.parent.registered(),
            rows=hashlib.sha256(dest.read_bytes()).hexdigest(),
        ),
    )
    print(len(rows), dict(outcomes), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=7)
    write(p.parse_args().workers)

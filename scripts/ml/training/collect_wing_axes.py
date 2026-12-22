"""Prepare disjoint development roofs and cache only aerial inputs for independent test roofs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_wing_axes as model
from . import confirm_roof_faces as prior
from . import roof_wing_roster as reserve
from . import train_roof_face_release as train
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import matching

WORK = reserve.WORK
OUT = reserve.OUT
digest = prior.old.digest


def init():
    import onnxruntime as ort

    ort.disable_telemetry_events()
    cv2.setNumThreads(1)


def parent(uid, photo, roof, g):
    checksum = prior.old.data.cases.data.input_hash(photo, roof, g)
    registered = digest(model.parent.CARD)
    path = WORK / "parents" / (registered[:12] + "-" + uid + "-" + checksum[:14] + ".json.gz")
    if path.exists():
        result = saved(path)
        if result["input"] == checksum and result["model"] == registered:
            return result["graph"], checksum
    graph = model.parent.predict(photo, roof, g)
    compressed(path, dict(input=checksum, model=registered, graph=graph))
    return graph, checksum


def development(job, split, part):
    tile, region = job
    if region != "bern":
        for uid, im, roof, g, ref, judge, _ in train.observed(job, split, 0):
            yield str(uid), im, roof, g, ref, judge
        return
    with np.load(train.data.labels.FOLDER / split / (tile + "-bern.npz")) as data:
        ids = sorted(
            (str(uid) for uid in data["ids"]),
            key=lambda uid: hashlib.sha256(("wing-axes/" + uid).encode()).digest(),
        )
    # The sampling order and limit depend only on building identity.
    keep = set(ids[: (320 if split == "train" else 145)][part::4])
    src, spec = train.data.labels.crests.bern_sets()[tile]
    for uid, im, roof, g, shift, tri in train.data.labels.crests.registered_roofs(src, tile, spec):
        if uid in keep:
            yield uid, im, roof, g, train.data.labels.swiss_lines(tri, g, shift), None


def matches(k, refs, coords, g):
    if k == "apex":
        a = np.asarray(refs).reshape(-1, 2)
        b = np.asarray(coords).reshape(-1, 2)
        return np.linalg.norm(a[:, None] - b, axis=2) * g <= 0.50
    return matching(np.asarray(refs) * g, np.asarray(coords) * g)


def labels(k, truth, options, graph, g, judge):
    coords = [r["points"] for r in options]
    if k == "apex":
        previous = [p["point"] for p in graph["apexes"]]
    else:
        previous = [p["points"] for p in graph["lines"] if p["kind"] == k]
    if judge is not None and k == "apex":
        return None
    all_hits = matches(k, truth, coords, g)
    if k == "apex":
        from .validate_victorian_apexes import find

        matched = {i for i, _ in find(truth, previous, g)}
    else:
        matched = {
            i
            for i, _ in prior.old.human.line_match_pairs(
                (np.asarray(truth) * g).tolist(), (np.asarray(previous) * g).tolist()
            )
        }
    remaining = [i for i in range(len(truth)) if i not in matched]
    if judge is None or not coords:
        outside = np.ones(len(coords), bool)
    else:
        types = np.asarray(judge(coords))
        outside = (types >= 0) & (types != model.parent.trial.KINDS.index(k) + 1)
    return dict(
        marks=len(truth),
        missed=remaining,
        matches=[np.flatnonzero(h).tolist() for h in all_hits.T],
        knownFalse=outside.tolist(),
    )


def jobs(split):
    for job in train.data.labels.crests.jobs(split):
        for part in range(4 if job[1] == "bern" else 1):
            yield split, job, part


def folder():
    return WORK / ("samples-" + digest(model.__file__)[:12] + "-" + digest(__file__)[:10])


def collect(args):
    split, job, part = args
    path = folder() / (split + "-" + job[0] + "-" + job[1] + "-" + str(part) + ".json.gz")
    if path.exists():
        return
    rows = []
    city = "Bern" if job[1] == "bern" else "Christchurch"
    for uid, im, roof, g, truth, judge in development(job, split, part):
        base, signature = parent(uid, im, roof, g)
        evidence = model.measured(im, roof, g, base, include_occupied=True)
        data = {}
        for k, opts in evidence.items():
            if truth.get(k) is None:
                continue
            targets = labels(k, truth[k], opts, base, g, judge)
            if targets is not None:
                data[k] = dict(candidates=opts, **targets)
        rows.append(dict(id=uid, city=city, photo=signature, g=g, data=data))
    compressed(path, rows)
    print(split, *job, part, len(rows), flush=True)


def fresh_jobs():
    yield from (("Bern", tile) for tile in reserve.TILES)
    yield from (("Christchurch", uid) for uid in sorted(reserve.roster()[1]))


def cache_original(job):
    for uid, im, roof, g in reserve.frames(*job):
        parent(uid, im, roof, g)
    print(*job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "test-inputs"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=init) as ex:
        if args.stage == "development":
            list(ex.map(collect, [*jobs("validation"), *jobs("train")]))
        else:
            list(ex.map(cache_original, fresh_jobs()))

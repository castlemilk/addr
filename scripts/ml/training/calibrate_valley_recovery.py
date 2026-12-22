"""Choose withdrawals and additions on disjoint validation roofs and retain the whole trade-off."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import mapping, shape

from .. import roof_valley_recovery as model
from ..scene_training import atomic_json
from .continuity_cases import cases
from .evaluate_valley_network import valley_score
from .fit_valley_network import case_keys
from .fit_valley_recovery import WORK
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs

RETENTION = [
    0,
    0.001,
    0.002,
    0.004,
    0.008,
    0.015,
    0.025,
    0.04,
    0.06,
    0.09,
    0.13,
    0.17,
    0.23,
    0.30,
    0.38,
]
ADMISSION = [1.01, *np.arange(0.97, 0.16, -0.025).round(3).tolist(), model.MIN_PROPOSAL]
PAIR_CUTS = [1.01, 0.60, 0.48, 0.40, 0.32, 0.25, 0.20, 0.16, 0.12]
FIELDS = ("matched", "wrong", "unconfirmed", "coveredM", "reachingCorrectEave")
TIERS = ("automatic", "review")
LIMITS = (2, 3)


def compact(layer):
    return {"lines": layer["lines"], "apexes": layer["apexes"]}


def point_key(points):
    return tuple(np.asarray(points, dtype=float).flatten())


def ballot(uid, photo, roof, g, refs, classify, weights):
    before = model.prior.predict(photo, roof, g)
    pool = model.evidence.measure(photo, roof, g, before)
    old, ranked = model.choices(pool, weights)
    pairs = model.paired_returns(photo, roof, g, before) if pool is not None else []
    layers = [compact(before), compact(before["reviewCrests"])]
    rows = [r for layer in layers for r in layer["lines"] if r["kind"] == "valley"]
    keyed = {point_key(r["points"]): r["points"] for r in [*rows, *ranked, *pairs]}
    classified = (
        []
        if classify is None
        else list(zip(keyed.values(), map(int, classify(list(keyed.values()))), strict=True))
    )
    return dict(
        id=uid,
        roof=mapping(roof),
        g=g,
        refs={k: refs[k] for k in ("valley", "hip", "ridge")},
        complete=classify is None,
        classified=classified,
        layers=layers,
        confidence=[[key[0], list(key[1]), v] for key, v in old.items()],
        ranked=ranked,
        pairs=pairs,
    )


def make_ballots(args):
    split, job = args
    cv2.setNumThreads(1)
    folder = WORK / split
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(WORK / "weights.npz", allow_pickle=False) as loaded:
        weights = dict(loaded)
    rows = []
    for uid, photo, roof, g, refs, clf in cases(job):
        rows.append(ballot(case_keys(job, [uid])[0], photo, roof, g, refs, clf, weights))
    data = dict(
        parent=digest(model.prior.REGISTRATION),
        weights=digest(WORK / "weights.npz"),
        evidence=digest(model.evidence.__file__),
        selector=digest(model.__file__),
        rows=rows,
    )
    path = folder / ("-".join(job) + ".json.gz")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(),
            compresslevel=2,
            mtime=0,
        )
    )
    os.replace(tmp, path)
    print(split, job, len(rows), flush=True)
    return path


class Scorer:
    def __init__(self, row):
        self.refs = row["refs"]
        self.g = row["g"]
        self.roof = shape(row["roof"])
        self.complete = row["complete"]
        self.classes = {point_key(p): c for p, c in row["classified"]}
        self.cache = {}
        self.totals = {}

    def classify(self, points):
        return np.array([self.classes[point_key(p)] for p in points], dtype=int)

    def counts(self, rows):
        key = tuple(point_key(r["points"]) for r in rows if r["kind"] == "valley")
        if key not in self.totals:
            self.totals[key] = valley_score(
                self.refs,
                rows,
                self.roof,
                self.g,
                self.complete,
                None if self.complete else self.classify,
                self.cache,
            )
        return self.totals[key]

    def vector(self, rows):
        counts = self.counts(rows)
        return np.asarray([counts[k] for k in FIELDS])


def confidence(row):
    return {(i, tuple(p)): v for i, p, v in row["confidence"]}


def load(path):
    data = json.loads(gzip.decompress(path.read_bytes()))
    expected = (
        digest(model.prior.REGISTRATION),
        digest(WORK / "weights.npz"),
        digest(model.evidence.__file__),
        digest(model.__file__),
    )
    if tuple(data[k] for k in ("parent", "weights", "evidence", "selector")) != expected:
        raise ValueError("Frozen candidate data do not match the model")
    return data["rows"]


def curve_area(job):
    path, retained, admitted = job
    cuts = RETENTION if retained is None else ADMISSION if admitted is None else PAIR_CUTS
    totals = np.zeros((2, len(cuts), len(FIELDS)))
    ids = []
    for row in load(path):
        ids.append(row["id"])
        scorer = Scorer(row)
        old = confidence(row)
        for tier, layer in enumerate(row["layers"]):
            previous = scorer.vector(layer["lines"])
            if retained is None:
                for j, c in enumerate(cuts):
                    keep, _ = model.retained(layer["lines"], old, c)
                    totals[tier, j] += scorer.vector(keep) - previous
            else:
                keep, _ = model.retained(layer["lines"], old, retained[tier])
                reserved = model.alternate_axes(layer, row["layers"][1 - tier])
                if admitted is None:
                    additions = model.additions(
                        keep, row["ranked"], row["g"], min(cuts), LIMITS[tier], reserved
                    )
                else:
                    keep = keep + model.additions(
                        keep, row["ranked"], row["g"], admitted[tier], LIMITS[tier], reserved
                    )
                    additions = model.additions(
                        keep, row["pairs"], row["g"], min(cuts), 3, reserved
                    )
                for j, c in enumerate(cuts):
                    out = keep + [r for r in additions if r["score"] >= c]
                    totals[tier, j] += scorer.vector(out) - previous
    return ids, totals


def region_curves(paths, retained, workers, admitted=None):
    totals = {s: None for s in ("Bern", "Christchurch")}
    ids = []
    with ProcessPoolExecutor(workers) as pool:
        for keys, a in pool.map(curve_area, [(p, retained, admitted) for p in paths]):
            if keys:
                region = keys[0][0]
                if any(k[0] != region for k in keys):
                    raise ValueError("Mixed geography")
                totals[region] = a if totals[region] is None else totals[region] + a
                ids.extend(keys)
    return ids, totals


def select(paths, workers):
    training = json.loads((WORK / "training.json").read_bytes())
    ids, drop = region_curves(paths, None, workers)
    keyset = set(map(tuple, ids))
    known = json.loads(Path(".run/roof-valleys-v13/dev-ids.json").read_bytes())
    if (
        len(ids) != len(keyset)
        or set(map(tuple, training["ids"])) != set(map(tuple, known["train"]))
        or set(map(tuple, training["ids"])) & keyset
        or keyset != set(map(tuple, known["validation"]))
    ):
        raise ValueError("Validation roof identities changed or overlap fitting")
    removed = []
    for i in range(2):
        eligible = []
        for j, c in enumerate(RETENTION):
            regions = [a[i, j] for a in drop.values()]
            hit, wrong, unknown, metres, tips = sum(regions)
            # Only withdraw low-support lines when signed branch counts are protected
            # on both geographies. Partial metre coverage can move by at most one metre.
            if (
                all(r[0] >= 0 and r[4] >= 0 for r in regions)
                and metres >= -1
                and (not i or c <= removed[0])
            ):
                eligible.append((-wrong, -unknown, -c, c))
        removed.append(max(eligible)[-1])
    _, add = region_curves(paths, removed, workers)
    chosen = []
    for i in range(2):
        feasible = []
        for j, c in enumerate(ADMISSION):
            if i and c > chosen[0]:
                continue
            v = [a[i, j] for a in add.values()]
            h, w, unknown, m, tips = sum(v)
            if (
                all(r[0] >= 0 and r[1] <= 0 and r[4] >= 0 for r in v)
                and m >= -1
                and unknown <= len(ids) * (0.02 if i == 0 else 0.04)
            ):
                feasible.append((h, tips, m, -w, c))
        chosen.append(max(feasible)[-1] if feasible else (chosen[0] if i else 1.01))
    _, pairs = region_curves(paths, removed, workers, chosen)
    paired = []
    for i in range(2):
        feasible = []
        for j, c in enumerate(PAIR_CUTS):
            delta = [a[i, j] - a[i, 0] for a in pairs.values()]
            h, w, unconfirmed, metres, tips = sum(delta)
            if any(d[0] < 0 or d[4] < 0 for d in delta) or metres < -0.01:
                continue
            if not i:
                # Automatic use needs three new measured branches from this mechanism.
                if h >= 3 and w <= 0.5 * h and unconfirmed <= 0.01 * len(ids):
                    feasible.append((h, tips, -w, c))
            # The anchored four-arm pattern is also an inspection cue. Keep the widest
            # review setting within an explicit budget of additional errors and unknowns.
            elif (
                c <= paired[0]
                and w <= 0.004 * len(ids) + 0.5 * h
                and unconfirmed <= 0.015 * len(ids)
            ):
                feasible.append((-c, h, -w, c))
        paired.append(max(feasible)[-1] if feasible else (paired[0] if i else 1.01))
    weights = WORK / "weights.npz"
    sha = digest(weights)
    name = "roof-valley-recovery-v14-" + sha[:16] + ".npz"
    model.REGISTRATION.parent.mkdir(exist_ok=True, parents=True)
    if not model.REGISTRATION.with_name(name).exists():
        shutil.copyfile(weights, model.REGISTRATION.with_name(name))
    if digest(model.REGISTRATION.with_name(name)) != sha:
        raise ValueError("Fitted weight file changed")
    card = dict(
        version=model.VERSION,
        weights=sha,
        weightsFile=name,
        parent=digest(model.prior.REGISTRATION),
        evidence=digest(model.evidence.__file__),
        selector=digest(model.__file__),
        branchWeights=model.evidence.branch.checkpoint()[1],
        endpointWeights=model.valley_traces.checkpoint()[1],
        training={k: v for k, v in training.items() if k != "ids"},
        trainingIds=hashlib.sha256(json.dumps(sorted(training["ids"])).encode()).hexdigest(),
        validationIds=hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),
        calibration=dict(
            roofs=len(ids),
            areas=jobs("validation"),
            fields=FIELDS,
            retainCuts=RETENTION,
            addCuts=ADMISSION,
            pairedCuts=PAIR_CUTS,
            retention={k: v.round(5).tolist() for k, v in drop.items()},
            admissions={k: v.round(5).tolist() for k, v in add.items()},
            endToEnd={k: v.round(5).tolist() for k, v in pairs.items()},
        ),
    )
    for i, k in enumerate(TIERS):
        card[k] = dict(retain=removed[i], add=chosen[i], limit=LIMITS[i], paired=paired[i])
        print(
            k,
            card[k],
            {s: a[i, PAIR_CUTS.index(paired[i])].tolist() for s, a in pairs.items()},
            flush=True,
        )
    atomic_json(model.REGISTRATION, card)


def main(workers):
    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(make_ballots, [("validation", j) for j in jobs("validation")]))
    select(paths, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    main(parser.parse_args().workers)

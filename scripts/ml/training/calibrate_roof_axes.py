"""Calibrate on development geography, freeze the policy and weights before regional testing."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np

from .. import roof_axis_selection as selection
from .. import roof_pair_axes as model
from ..scene_training import atomic_json
from . import fit_roof_axes as fit
from . import reserve_roof_axes as reserve
from .calibrate_fold_endpoints import measure
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import WORK as OLD
from .fit_fold_endpoints import iterator, jobs
from .fit_parallel_folds import controls
from .fit_roof_axes import WORK
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved
from .score_parallel_folds import delta, scored

parent = model.parent


def options():
    return [
        dict(native=n, independentEnd=e) for n, e in product((0.72, 0.80, 0.85), (0.55, 0.70, 0.82))
    ]


def versions(photo, roof, g, base, release):
    v = parent.consensus.hypotheses(photo, roof, g, base, release)
    v["v17.1"] = parent.protect(photo, roof, g, v, release[1][1])
    return v


def control_graph(frame, refs, release):
    old, (card, weights), latest = release
    graph, pairs, real = controls(frame, refs)
    p, xx = measure(frame, graph, pairs, old)
    prob = model.optical.infer(xx, weights)
    v16 = model.optical.decide(graph, pairs, p, prob, xx, card["policy"])
    v17 = parent.consensus.decide(graph, pairs, p, v16, prob, xx, frame.g, latest["policy"])
    lookup = {}
    for pair, a, scores in zip(pairs, xx, prob, strict=True):
        i, j = pair.indices
        for k, (s, t) in enumerate(((i, j), (j, i))):
            lookup[graph["lines"][s]["id"], graph["lines"][t]["id"]] = (
                a[k],
                scores[k],
                scores[1 - k],
            )
    guarded = parent.safeguard(graph, p, v16, v17, lambda i, j: lookup.get((i, j)))
    return graph, guarded, pairs, real, p["parallelResolutions"]


def control_losses(graph, output, real):
    current = {r["id"]: r["points"] for r in output["lines"]}
    # Controls are the exact two surveyed axes. Count even a moved endpoint as a changed control.
    return sum(
        any(current.get(graph["lines"][i]["id"]) != graph["lines"][i]["points"] for i in pair)
        for pair in real
    )


def fingerprint(ids):
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def validate_job(job):
    cv2.setNumThreads(1)
    path = WORK / "validation" / ("-".join(job) + ".json.gz")
    binding = [
        digest(p)
        for p in (
            selection.__file__,
            model.__file__,
            __file__,
            WORK / "weights.npz",
            parent.REGISTRATION,
        )
    ]
    if path.exists():
        cached = saved(path)
        if cached["binding"] == binding:
            return cached
    with np.load(WORK / "weights.npz", allow_pickle=False) as w:
        forests = model.forests(dict(w))
    settings = options()
    outcomes = [Counter() for _ in settings]
    roofs = []
    release = parent.consensus.releases()
    control_count = 0
    for uid, photo, roof, g, refs, clf, base in iterator("validation", job):
        roofs.extend(case_keys(job, [uid]))
        v = versions(photo, roof, g, base, release)
        frame = model.optical.Aerial(photo, roof, g)
        if clf is None:
            graph, before, pairs, real, votes = control_graph(frame, refs, release)
            control_count += len(real)
            if real:
                choices = selection.prepare(frame, graph, before, forests, pairs, votes)
                for stats, opt in zip(outcomes, settings, strict=True):
                    stats["surveyLost"] += control_losses(
                        graph, selection.resolve(before, choices, opt), real
                    )
        for tier, original in layers(base).items():
            before = layers(v["v17.1"])[tier]
            choices = selection.prepare(
                frame,
                original,
                before,
                forests,
                original_decisions=layers(v["v15"])[tier]["parallelResolutions"],
            )
            if not choices:
                continue
            cache, memo = {}, {}
            old = scored(refs, before["lines"], roof, g, clf is None, clf, cache)
            for stats, opt in zip(outcomes, settings, strict=True):
                new = selection.resolve(before, choices, opt)
                if not new["axisAdjustments"]:
                    continue
                key = tuple(
                    (a["kept"], tuple(np.ravel(a["after"]))) for a in new["axisAdjustments"]
                )
                if key not in memo:
                    now = scored(refs, new["lines"], roof, g, clf is None, clf, cache)
                    change = delta(old, now)
                    change["gained"] = sum(
                        len(now[k][1] - old[k][1]) for k in model.pair_model.KINDS
                    )
                    change["falseRidges"] = old["ridge"][0]["wrong"] - now["ridge"][0]["wrong"]
                    memo[key] = change
                stats.update({tier + "." + k: value for k, value in memo[key].items()})
    entry = dict(
        binding=binding, ids=roofs, settings=settings, outcomes=outcomes, controls=control_count
    )
    compressed(path, entry)
    print(job, len(roofs), flush=True)
    return entry


def calibrate(workers):
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(validate_job, jobs("validation")))
    ids = [tuple(i) for a in areas for i in a["ids"]]
    training = read(WORK / "fit.json")
    if (
        training["model"] != digest(model.__file__)
        or training["trainingCode"] != digest(fit.__file__)
        or training["weights"] != digest(WORK / "weights.npz")
    ):
        raise ValueError("Training evidence or weights changed since fitting")
    train = set(map(tuple, read(OLD / "fit.json")["ids"]))
    old = read(parent.REGISTRATION)["validation"]
    if (
        len(ids) != len(set(ids))
        or fingerprint(ids) != old["ids"]
        or train.intersection(ids)
        or fingerprint(train) != training["trainIds"]
    ):
        raise ValueError("Physical development splits changed")
    trials = []
    for i, opt in enumerate(options()):
        counts = Counter()
        regions = {}
        for a in areas:
            stats = a["outcomes"][i]
            counts.update(stats)
            regions.setdefault(a["ids"][0][0], Counter()).update(stats)
        trials.append(dict(policy=opt, counts=counts, regions=regions))

    def rank(t):
        c = t["counts"]
        # Retain all measured neighbour controls. Balance false detections and individual
        # missed branches, then prefer the setting which recovers more complete lengths.
        net = c["review.gained"] - c["review.lost"]
        return (
            c["surveyLost"] == 0,
            c["review.lost"] == 0 and c["automatic.lost"] == 0 and c["review.eavesLost"] == 0,
            net >= 0 and c["review.eavesLost"] == 0,
            c["review.falseRidges"]
            + 3 * net
            - 3 * c["review.referencePairsLost"]
            - 3 * c["review.eavesLost"],
            -c["review.lost"],
            -c["automatic.lost"],
            -c["review.metres"],
        )

    chosen = max(trials, key=rank)
    if chosen["counts"]["surveyLost"]:
        raise ValueError("Every calibration policy damaged a surveyed neighbour")
    weights = WORK / "weights.npz"
    frozen = model.REGISTRATION.with_name("roof-pair-axes-v18-" + digest(weights)[:16] + ".npz")
    if not frozen.exists() or digest(frozen) != digest(weights):
        shutil.copyfile(weights, frozen)
    atomic_json(WORK / "operating-points.json", trials)
    card = dict(
        version=model.VERSION,
        model=digest(model.__file__),
        selection=digest(selection.__file__),
        features=model.AXIS_FEATURES,
        parent=digest(parent.REGISTRATION),
        weightsFile=frozen.name,
        weights=digest(weights),
        training=training,
        policy=chosen["policy"],
        reservedGeography=digest(reserve.MANIFEST),
        confirmationGeography=digest(reserve.FINAL_MANIFEST),
        validation=dict(
            roofs=len(ids),
            ids=fingerprint(ids),
            surveyPairs=sum(a["controls"] for a in areas),
            results=chosen["counts"],
            regions=chosen["regions"],
            calibration=digest(__file__),
        ),
    )
    atomic_json(model.REGISTRATION, card)
    print(json.dumps(chosen, indent=2), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--workers", type=int, default=6)
    calibrate(a.parse_args().workers)

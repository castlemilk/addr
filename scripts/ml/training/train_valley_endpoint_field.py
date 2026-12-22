"""Fit an aerial endpoint heat score on paired valley traces and on independent training corners."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_endpoint_field as model
from ..scene_training import atomic_json
from . import collect_wing_axes as dev
from . import confirm_wing_guard as previous
from . import valley_endpoint_batch as batch
from . import valley_endpoint_roster as study
from .prepare_parallel_folds import compressed
from .train_valley_branches import export, matching

PAIRS = previous.OUT / "valley-endpoint-training.json"
OUT = study.OUT
BEFORE, AFTER = "v33.2", "v34"


@cache
def pairs():
    return {r["id"]: r for r in json.loads(PAIRS.read_bytes())["roofs"]}


def integer(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def folder():
    return study.WORK / (
        "training-" + dev.digest(model.__file__)[:10] + "-" + dev.digest(__file__)[:10]
    )


def parts(split):
    return [j for j in dev.jobs(split) if j[1][1] == "bern"]


def path(job):
    split, (tile, _), part = job
    return folder() / f"{split}-{tile}-{part}.npz"


def distances(lines, truth):
    """Endpoint errors in metres under the better of the two undirected assignments."""
    if not len(truth):
        return np.full(len(lines), np.inf)
    d = np.linalg.norm(lines[:, None] - truth[None], axis=-1).max(-1)
    e = np.linalg.norm(lines[:, None] - truth[None, :, ::-1], axis=-1).max(-1)
    return np.minimum(d, e).min(1)


def subset(rng, ids, limit):
    return rng.choice(ids, min(len(ids), limit), replace=False)


def collect(job):
    dest = path(job)
    if dest.exists():
        return
    split, (tile, region), part = job
    x, y, w, groups = [], [], [], []
    full_x, full_p, choices, studied = [], [], [], []
    count = 0
    for uid, image, roof, g, truth, _ in dev.development((tile, region), split, part):
        paired = pairs().get(uid)
        if not paired and integer("train-neighbour/" + uid) % 5:
            continue
        bank = model.Endpoints(image, roof, g)
        if not bank.anchors:
            if paired:
                raise ValueError("Missing returning eave on paired training roof " + uid)
            continue
        if paired and (
            batch.fingerprint(image, roof, g) != paired["inputHash"]
            or g != paired["metresPerPixel"]
        ):
            raise ValueError("Pair does not belong to this original aerial")
        targets = np.asarray(truth["valley"]).reshape(-1, 2, 2) * g
        anchors = np.array([a.start for a in bank.anchors])
        near = {}
        for k, item in enumerate(paired["pairs"] if paired else []):
            ref = np.array(item["surveyedValley"]) * g
            wrong = np.array(item["competingProposal"]) * g
            a = int(np.linalg.norm(anchors - wrong[0], axis=1).argmin())
            near.setdefault(a, []).append((k, ref, wrong, not item["matchingProposals"]))
        rng = np.random.default_rng(integer(uid))
        count += 1
        studied.append(uid)
        for j, anchor in enumerate(bank.anchors):
            candidates = bank.candidates(anchor)
            if not len(candidates):
                if j in near:
                    raise ValueError("No search region on paired training eave")
                continue
            e = distances(candidates, targets)
            positive = np.flatnonzero(e <= 0.65)
            negative = np.flatnonzero(e >= 1.15)
            # Sample independent places on the roof, including near-miss endpoints on the same ray.
            keep = np.unique(
                np.r_[
                    subset(rng, positive, 28),
                    subset(rng, negative, 38),
                    subset(rng, np.flatnonzero((e > 0.9) & (e < 2.4)), 24),
                ]
            )
            if j in near:
                feature = bank.features(anchor, candidates)
                off = sum(len(a) for a in full_x)
                full_x.append(feature)
                full_p.append(candidates)
                for k, ref, wrong, hard in near[j]:
                    x.append(bank.features(anchor, np.stack([ref, wrong])))
                    y.extend([1, 0])
                    weight = 20 if hard else 12
                    w.extend([weight, weight])
                    groups.extend([tile, tile])
                    choices.append(
                        dict(
                            id=uid,
                            pair=k,
                            hard=hard,
                            start=off,
                            end=off + len(feature),
                            target=ref.tolist(),
                            wrong=wrong.tolist(),
                        )
                    )
                sample = feature[keep]
            else:
                sample = bank.features(anchor, candidates[keep]) if len(keep) else None
            if len(keep):
                x.append(sample)
                ys = e[keep] <= 0.65
                y.extend(ys)
                groups.extend([tile] * len(keep))
                w.extend(np.where(ys, 2.2 if j in near else 1.4, 0.60 if j in near else 0.32))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if x:
        xs = np.vstack(x).astype(np.float32)
        cols = xs.shape[-1]
    else:
        xs = np.empty((0, 0), np.float32)
        cols = 0
    np.savez_compressed(
        dest,
        x=xs,
        y=np.asarray(y, bool),
        w=np.asarray(w, np.float32),
        group=np.asarray(groups),
        fullX=np.vstack(full_x).astype(np.float32) if full_x else np.empty((0, cols), np.float32),
        fullP=np.vstack(full_p).astype(np.float32) if full_p else np.empty((0, 2, 2), np.float32),
        choices=json.dumps(choices),
        roofs=np.asarray(studied),
    )
    print(tile, part, "roofs", count, "pairs", len(choices), "samples", len(y), flush=True)


def estimator(x, y, w):
    alg = HistGradientBoostingClassifier(
        max_iter=105,
        max_leaf_nodes=14,
        max_depth=5,
        min_samples_leaf=22,
        l2_regularization=5,
        learning_rate=0.075,
        early_stopping=False,
        random_state=3401,
    )
    with threadpool_limits(limits=3):
        alg.fit(x, y, sample_weight=w)
        params = export(alg)
        if not np.allclose(
            alg.predict_proba(x[::113])[:, 1], model.probabilities(x[::113], params), atol=1e-6
        ):
            raise ValueError("Native endpoint weights differ from fit")
    return alg, params


def fit():
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("The held-out drawing is frozen")
    blocks = []
    for j in parts("train"):
        with np.load(path(j), allow_pickle=False) as f:
            blocks.append(dict(f))
    x = np.vstack([b["x"] for b in blocks if len(b["x"])])
    y = np.concatenate([b["y"] for b in blocks])
    w = np.concatenate([b["w"] for b in blocks])
    groups = np.concatenate([b["group"] for b in blocks if len(b["group"])])
    ids = {str(uid) for b in blocks for uid in b["roofs"]}
    roster = dev.prior.old.read(dev.OUT / "training.json")["roster"]
    valid = {uid for city, uid in roster["validation"] if city == "Bern"}
    if ids & valid or ids & study.roster():
        raise ValueError("Training split overlaps other roofs")
    checks = []
    for tile in sorted(set(groups)):
        alg, _ = estimator(x[groups != tile], y[groups != tile], w[groups != tile])
        for b in blocks:
            if not len(b["fullX"]) or b["group"][0] != tile:
                continue
            with threadpool_limits(limits=2):
                scores = alg.predict_proba(b["fullX"])[:, 1]
            for q in json.loads(b["choices"].item()):
                s = scores[q["start"] : q["end"]]
                lines = b["fullP"][q["start"] : q["end"]].astype(float)
                ref = np.array(q["target"])
                p = lines[int(np.argmax(s))].copy()
                around = (np.linalg.norm(lines[:, 1] - p[1], axis=1) <= 0.57) & (
                    s >= s.max() - 0.065
                )
                p[1] = np.average(
                    lines[around, 1], axis=0, weights=np.exp(20 * (s[around] - s.max()))
                )
                checks.append(
                    dict(
                        id=q["id"],
                        pair=q["pair"],
                        tile=tile,
                        previouslyMissing=q["hard"],
                        oldEndpointErrorM=round(
                            float(np.linalg.norm(np.array(q["wrong"])[1] - ref[1])), 4
                        ),
                        endpointErrorM=round(float(np.linalg.norm(p[1] - ref[1])), 4),
                        anyNewMatch=bool(matching([ref], lines).any()),
                        selectedMatch=bool(matching([ref], [p]).any()),
                        pointsM=p.tolist(),
                    )
                )
    if (
        len(checks) != 218
        or sum(r["previouslyMissing"] for r in checks) != 103
        or len({(r["id"], r["pair"]) for r in checks}) != 218
    ):
        raise ValueError("Missing or repeated supervised pair")
    _, params = estimator(x, y, w)
    np.savez_compressed(model.WEIGHTS, **params)
    compressed(OUT / "training-endpoints.json.gz", checks)
    stats = {}
    for name, chunk in [
        ("all", checks),
        ("previously missing", [r for r in checks if r["previouslyMissing"]]),
    ]:
        stats[name] = dict(
            pairs=len(chunk),
            searchMatches=sum(r["anyNewMatch"] for r in chunk),
            rankedMatches=sum(r["selectedMatch"] for r in chunk),
            originalMedianEndErrorM=round(
                float(np.median([r["oldEndpointErrorM"] for r in chunk])), 3
            ),
            newMedianEndErrorM=round(float(np.median([r["endpointErrorM"] for r in chunk])), 3),
        )
    atomic_json(
        OUT / "training.json",
        dict(
            weights=dev.digest(model.WEIGHTS),
            code=dev.digest(model.__file__),
            pairPack=dev.digest(PAIRS),
            crossValidation=stats,
            sampleCount=len(y),
            positiveCount=int(y.sum()),
            trainRoofs=sorted(ids),
        ),
    )
    print("Held out each of five training tiles in turn", stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("collect", "fit"))
    cli.add_argument("--workers", type=int, default=7)
    a = cli.parse_args()
    if a.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(a.workers, initializer=dev.init) as ex:
            list(ex.map(collect, parts("train")))

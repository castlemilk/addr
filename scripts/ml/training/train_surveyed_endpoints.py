"""Fit endpoint continuation to an independent flight on geographically separate training roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .. import roof_endpoint_completion as model
from ..scene_training import atomic_json
from . import endpoint_roofs as data
from . import roof_return_judge as survey
from . import survey_valley_continuity as trough
from .prepare_parallel_folds import compressed, saved

WEIGHTS = model.REGISTRATION.with_name("surveyed-endpoint-weights-v25.json")
EVIDENCE = data.OUT / "fit-examples.json.gz"


@cache
def selection():
    fresh = data.roster()[1]
    challenge = data.previous.roster()[1]
    old = data.src.roster()[1]
    rows = {uid: ("archive", r) for uid, r in old.items()}
    rows.update({uid: ("new", r) for uid, r in fresh.items() if r["split"] == "fit"})
    forbidden = [*challenge.values(), *(r for r in fresh.values() if r["split"] == "confirm")]
    if rows.keys() & {r["id"] for r in forbidden} or {r["tile"] for _, r in rows.values()} & {
        r["tile"] for r in forbidden
    }:
        raise ValueError("Fitting roofs overlap the test panels")
    return rows


def examples(uid):
    cv2.setNumThreads(1)
    src, row = selection()[uid]
    im, roof, g, b, native = (
        data.inputs(uid) if src == "new" else data.src.inputs(uid, original=True)
    )
    early = data.src.last.raw.points(
        uid, b, g, register=data.EARLY if src == "new" else data.src.EARLY
    )
    later = data.src.last.verification.points(
        uid, b, g, register=data.TRAIN_LATE if src == "new" else data.src.LATE
    )
    judge = survey.Judge(later, 1.0)
    image = model.parent.Aerial(im, roof, g, native)
    segments = sorted(image.lines, key=lambda q: -model.unit(q)[1])[:48]
    records = []
    for i, p in enumerate(segments):
        u, length = model.unit(p)
        if length < 2.15:
            continue
        qs = [("seam", p)]
        if length >= 4.4:
            # Inner samples simulate a detector that stopped early. Outer samples can
            # land beyond the true junction; their label comes from the separate flight.
            reverse = p if i % 2 == 0 else p[::-1]
            d, _ = model.unit(reverse)
            qs.extend(
                [
                    (
                        "clipped",
                        np.array([reverse[1] - d * min(4.5, 0.72 * length), reverse[1] - 0.15 * d]),
                    ),
                    ("past", np.array([reverse[1] - d * 0.45, reverse[1] + d * 2.35])),
                ]
            )
        for mode, q in qs:
            cls = judge.profile(q)
            if cls < 0 or (cls == 3 and not trough.continuous_trough(later, q)):
                continue
            x = model.features(early, q)
            if x is not None:
                records.append([mode, int(cls), x.round(7).tolist()])
    validation = int(data.previous.order("calibrate-endpoint/" + row["tile"])[:5], 16) % 4 == 0
    return dict(id=uid, tile=row["tile"], validation=validation, samples=records)


def fit(records, kind):
    code = {"ridge": 1, "valley": 3}[kind]

    def xy(validation):
        samples = [
            (c, x) for r in records if r["validation"] == validation for _, c, x in r["samples"]
        ]
        return np.asarray([x for c, x in samples]), np.asarray([int(c == code) for c, x in samples])

    x, y = xy(False)
    mu, sd = x.mean(0), np.maximum(x.std(0), 0.01)
    z = (x - mu) / sd
    weights = np.where(y, 0.5 / y.sum(), 0.5 / (1 - y).sum())

    def loss(beta):
        logits = z @ beta[:-1] + beta[-1]
        err = weights * (expit(logits) - y)
        return np.sum(weights * (np.logaddexp(0, logits) - y * logits)) + 0.002 * np.sum(
            beta[:-1] ** 2
        ), np.r_[z.T @ err + 0.004 * beta[:-1], err.sum()]

    res = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not res.success:
        raise ValueError(res.message)
    w = dict(mean=mu.tolist(), scale=sd.tolist(), coef=res.x[:-1].tolist(), bias=float(res.x[-1]))
    vx, vy = xy(True)
    probabilities = np.array([model.probability(v, w) for v in vx])
    candidates = []
    for threshold in np.arange(0.50, 0.996, 0.005):
        selected = probabilities >= threshold
        tp = int(vy[selected].sum())
        fp = int(selected.sum() - tp)
        if tp >= 5 and tp / (tp + fp) >= 0.91:
            candidates.append((tp, -fp, -threshold))
    if not candidates:
        raise ValueError(f"No supported precision threshold for {kind}")
    tp, mfp, mt = max(candidates)
    w.update(
        threshold=round(float(-mt), 3),
        trainPos=int(y.sum()),
        trainNeg=int((1 - y).sum()),
        calibrationPos=int(vy.sum()),
        calibrationTP=tp,
        calibrationFP=-mfp,
    )
    return w


def train(workers):
    if EVIDENCE.exists():
        records = saved(EVIDENCE)
    else:
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(examples, sorted(selection()), chunksize=2))
        compressed(EVIDENCE, records)
    if {r["id"] for r in records} != set(selection()):
        raise ValueError("Fitting roster changed")
    weights = {k: fit(records, k) for k in ("ridge", "valley")}
    card = dict(
        features=model.FEATURES,
        weights=weights,
        examples=data.src.digest(EVIDENCE),
        roster=data.src.digest(data.MANIFEST),
        archive=data.src.digest(data.src.MANIFEST),
        fitRoofs=sum(not r["validation"] for r in records),
        calibrationRoofs=sum(r["validation"] for r in records),
    )
    if WEIGHTS.exists() and data.src.last.read(WEIGHTS) != {
        **card,
        "features": list(model.FEATURES),
    }:
        raise ValueError("Endpoint training weights changed")
    atomic_json(WEIGHTS, card)
    print(
        [
            (k, w["trainPos"], w["calibrationTP"], w["calibrationFP"], w["threshold"])
            for k, w in weights.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    train(p.parse_args().workers)

"""Calibrate the strip plus two independent corner votes on the calibration tiles."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from . import paired_eave_shadow_join as strip
from . import train_eave_fascia as train
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_eave_fascia import OUT, WORK

SPEC = OUT / "blend.json"


def line_scores(job):
    # Repeat the exact jitter and order used in the two-end experiment.
    idx, r = job
    x = r["input"]
    g = x["metresPerPixel"]
    _, p = train.truth(r)
    if p.is_empty or not p.is_valid or p.geom_type != "Polygon":
        return
    runs = list(train.steps(p, g))
    if not runs:
        return
    rng = np.random.default_rng(train.SEED + idx)
    line, v = map(np.stack, zip(*(runs[i] for i in rng.permutation(len(runs))[:6]), strict=True))
    line = line + rng.normal(0, 0.095, (len(line), 1, 2)) / g
    delta = v[:, None, :] * rng.uniform(0.22, 0.54, (len(line), 1, 1)) / g
    rgb = np.asarray(archive.bank.image(x))
    a, b = np.concatenate([line + delta, line]), np.concatenate([line, line - delta])
    val, clip = train.model.features(rgb, a, b, np.concatenate([v, v]), g)
    use = np.tile(~np.logical_or(*np.split(clip, 2)), 2)
    if not use.any():
        return
    # Restore CCW traversal for the original model.
    rev = np.sum(train.unit(line[:, 1] - line[:, 0])[:, ::-1] * [1, -1] * v, axis=1) < 0
    for z in a, b:
        z[np.tile(rev, 2)] = z[np.tile(rev, 2), ::-1]
    return val[use], strip.features(rgb, a[use], b[use], g)


def joint(ends, edge):
    prob = np.column_stack([ends, edge])
    return expit(logit(np.clip(prob, 1e-6, 1 - 1e-6)).mean(axis=1))


def sources():
    return {
        str(p): digest(p)
        for p in [Path(__file__), train.SPEC, strip.SPEC, WORK / "calibration.json"]
    }


def calibrate():
    v, z, _ = train.gather("calibration")
    corner, t = train.load()
    other, _ = strip.load()
    with ProcessPoolExecutor(4, initializer=old.infer.fit.data.fit.init) as pool:
        values = [
            r
            for r in pool.map(line_scores, enumerate(archive.data("calibration")), chunksize=25)
            if r is not None
        ]
    np.testing.assert_array_equal(v, np.vstack([r[0] for r in values]))
    s = expit(strip.photo.logits(np.vstack([r[1] for r in values]), other))
    votes = train.model.classify(v, corner)
    p = joint(votes, s)

    def pick(score, ok):
        for c in range(50, 101):
            row = train.grade((score >= c / 100) & ok, z)
            if row["wrong"] <= row["limit"]:
                return dict(t=c / 100, **row)

    results = dict(
        strip=pick(s, True),
        corners=pick(votes.mean(1), votes.min(1) >= 0.5),
        combined=pick(p, votes.min(1) >= 0.5),
    )
    assert results["corners"]["t"] == t
    winner = max(("combined", "corners"), key=lambda k: results[k]["recovered"])
    save(SPEC, dict(source=sources(), stats=results, winner=winner))
    print(results, winner)


def load():
    spec = read(SPEC)
    if spec["source"] != sources():
        raise ValueError("Changed calibration")
    w, t = train.load()
    return w, t, spec["stats"]["combined"]["t"], spec["winner"]


def choose(record, rgb, weights):
    w, t, c, policy = weights
    pred = train.model.predict(record, rgb, w, t)
    if "corners" in pred:
        ends = np.array(pred["corners"])
        score = float(joint(ends[None], record["confidence"])[0])
        add = bool(min(ends) >= 0.5 and score >= c)
        pred.update(cornerOnly=pred["action"] == "draw", combined=add, score=score)
        if policy == "combined":
            pred["action"] = "draw" if add else "hold"
    return pred


if __name__ == "__main__":
    calibrate()

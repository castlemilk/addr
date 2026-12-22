"""Calibrate complete roof proposals with position heads trained outside each paired roof's tile."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_endpoint_policy as policy
from ..scene_training import atomic_json
from . import calibrate_endpoint_routes as first
from . import train_valley_endpoint_field as train
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import export, matching

OUT = train.OUT


def held_heads():
    parts = []
    for job in train.parts("train"):
        with np.load(train.path(job), allow_pickle=False) as f:
            if len(f["x"]):
                parts.append((job[1][0], f["x"], f["y"], f["w"]))
    for tile in sorted({v[0] for v in parts}):
        nums = [s for s in parts if s[0] != tile]
        _, w = train.estimator(
            np.vstack([s[1] for s in nums]),
            np.concatenate([s[2] for s in nums]),
            np.concatenate([s[3] for s in nums]),
        )
        np.savez_compressed(train.study.WORK / ("eave-without-" + tile + ".npz"), **w)


def samples(job):
    tile = job[1][0]
    ids = set(train.dev.prior.old.read(OUT / "training.json")["trainRoofs"])
    path = train.study.WORK / "crossfitted-outlets" / f"{tile}-{job[2]}.json.gz"
    if path.exists():
        return
    with (
        np.load(train.study.WORK / ("routes-without-" + tile + ".npz"), allow_pickle=False) as fr,
        np.load(train.study.WORK / ("eave-without-" + tile + ".npz"), allow_pickle=False) as fe,
    ):
        e, r = dict(fe), dict(fr)
    rows = []
    for uid, im, roof, g, truth, _ in train.dev.development(job[1], "train", job[2]):
        if uid not in ids:
            continue
        base, _ = train.batch.previous(uid, im, roof, g)
        opts = policy.base.options(im, roof, g, base, e, r)
        _, x = policy.describe(opts, base, g)
        lines = np.asarray([o["points"] for o in opts]).reshape(-1, 2, 2)
        label = matching(np.asarray(truth["valley"]).reshape(-1, 2, 2) * g, lines * g).any(0)
        rows.append(dict(id=uid, x=x.tolist(), y=label.tolist()))
    compressed(path, rows)
    print("out-of-tile", tile, job[2], len(rows), flush=True)


def decision(rows, kind, used):
    results = []
    for mode in ("endpoint", "outlet", "combined"):
        top = [
            max((q for q in group if q["action"] == kind), key=lambda q: q[mode], default=None)
            for uid, group in rows
            if uid not in used
        ]
        top = [q for q in top if q]
        top.sort(key=lambda q: -q[mode])
        hit = fp = 0
        metres = 0
        # Also allow abstention on the whole class if new lines impose a net penalty on validation.
        results.append(dict(mode=mode, minimum=1.01, changed=0, hits=0, false=0, metres=0.0))
        for i, q in enumerate(top):
            h, f, m = q["gain"]
            hit += h
            fp += f
            metres += m
            if i < 2 or (i + 1 < len(top) and top[i + 1][mode] == q[mode]):
                continue
            results.append(
                dict(
                    mode=mode,
                    minimum=float(q[mode]),
                    changed=i + 1,
                    hits=int(hit),
                    false=int(fp),
                    metres=round(float(metres), 4),
                )
            )

    def value(r):
        return (
            r["hits"] - 1.25 * r["false"] + 0.018 * np.clip(r["metres"], -18, 18),
            r["hits"],
            -r["false"],
            r["metres"],
            -r["changed"],
        )

    best = max(results, key=value)
    rule = dict(mode=best["mode"], minimum=best["minimum"], limit=1, snapM=0.45, replaceOpen=True)
    accepted = {
        uid
        for uid, group in rows
        if uid not in used
        and any(q["action"] == kind and q[rule["mode"]] >= rule["minimum"] for q in group)
    }
    return rule, best, accepted


def fit():
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("Independent drawings already frozen")
    positive = set(train.dev.prior.old.read(OUT / "training.json")["trainRoofs"])
    cache = train.study.WORK / "baseline" / train.model.parent.registered()[:16]
    xs = []
    ys = []
    ws = []
    classified = set()

    def extend(uid, x, y):
        if uid in classified:
            raise ValueError("Duplicate calibration-training roof")
        classified.add(uid)
        if len(y):
            xs.extend(x)
            ys.extend(y)
            ws.extend([1 / max(1, len(y) / 5) ** 0.5] * len(y))

    for j in train.parts("train"):
        tile = j[1][0]
        for r in saved(train.study.WORK / "crossfitted-outlets" / f"{tile}-{j[2]}.json.gz"):
            extend(r["id"], r["x"], r["y"])
        for r in saved(first.path(j)):
            p = list(cache.glob(r["id"] + "-*.json.gz"))
            if len(p) != 1:
                raise ValueError("Ambiguous or missing registered training aerial")
            base = saved(p[0])["graph"]
            _, x = policy.describe(r["options"], base, 1000 / 4238)
            extend(r["id"], x, [q["matched"] for q in r["options"]])
    valid = [r for j in train.parts("validation") for r in saved(first.path(j))]
    validids = {r["id"] for r in valid}
    if (
        not positive <= classified
        or classified & validids
        or (validids | classified) & train.study.roster()
    ):
        raise ValueError("Cross-fitted calibration splits differ")
    x = np.array(xs, np.float32)
    y = np.array(ys, bool)
    w = np.array(ws) * np.where(y, 2, 1)
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=10,
        min_samples_leaf=20,
        learning_rate=0.065,
        l2_regularization=5,
        early_stopping=False,
        random_state=3412,
    )
    with threadpool_limits(limits=2):
        clf.fit(x, y, sample_weight=w)
        weights = export(clf)
    np.savez_compressed(policy.WEIGHTS, **weights)
    gains = {
        q["id"]: {p["anchor"]: p["gain"] for p in grp}
        for grp in saved(OUT / "validation-options.json.gz")
        for q in grp[:1]
    }
    choices = []
    for r in valid:
        conf = policy.confidences(r["options"], r["base"], r["g"], weights)
        applicable = gains.get(r["id"], {})
        choices.append(
            (
                r["id"],
                [{**q, "gain": applicable[q["anchor"]]} for q in conf if q["anchor"] in applicable],
            )
        )
    rules = {}
    stats = {}
    used = set()
    for action in ("repair", "add"):
        rules[action], stats[action], ids = decision(choices, action, used)
        used |= ids
    atomic_json(
        OUT / "repair-calibration.json",
        dict(
            crossFittedRoofs=len(positive),
            otherTrainingRoofs=len(classified - positive),
            trainingProposals=len(y),
            trainingMatches=int(y.sum()),
            validationRoofs=len(valid),
            validation=stats,
        ),
    )
    atomic_json(
        policy.CARD,
        dict(
            version=policy.VERSION,
            policyCode=train.dev.digest(policy.__file__),
            weights=train.dev.digest(policy.WEIGHTS),
            parent=train.dev.digest(train.model.CARD),
            calibration=train.dev.digest(OUT / "repair-calibration.json"),
            rules=rules,
        ),
    )
    print("Checks", stats, "on", len(valid), "roofs", flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("stage", choices=("collect", "fit"))
    c.add_argument("--workers", type=int, default=7)
    a = c.parse_args()
    if a.stage == "fit":
        fit()
    else:
        held_heads()
        with ProcessPoolExecutor(a.workers, initializer=train.dev.init) as pool:
            list(pool.map(samples, train.parts("train")))

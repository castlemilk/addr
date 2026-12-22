"""Learn full-line gains and damage to a previously matched line on geographic training folds."""

import itertools
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_full_line_guard as guard
from ..scene_training import atomic_json
from . import fit_full_valley_lines as fit
from . import full_line_guard_roster as confirm
from .prepare_parallel_folds import saved
from .train_valley_branches import export


def learn(rows):
    x, y, w = [], [], []
    for r in rows:
        for features, d in zip(r["x"], r["delta"], strict=True):
            hit, fp, whole, tips, length, extra, lost = d
            risk = lost > 0 or whole < 0 or tips < 0 or fp > 0 or length < -0.45
            finish = (whole > 0 or tips > 0) and not risk and extra <= max(0.8, 1.25 * length)
            x.append(features)
            y.append((risk, finish))
            w.append(1 / max(1, len(r["x"]) / 18) ** 0.5)
        for features, tag in zip(r["pairX"], r["pairY"], strict=True):
            x.append(features)
            y.append((tag in ("keep original", "tradeoff"), False))
            w.append(0.65)
        for features, tag in zip(r["augX"], r["augY"], strict=True):
            x.append(features)
            y.append((bool(tag[1]), bool(tag[0])))
            w.append(0.12)
    x = np.asarray(x, np.float32)
    y = np.asarray(y)
    w = np.asarray(w)
    weights = {}
    for i, name in enumerate(("protect", "finish")):
        target = y[:, i]
        multiplier = np.sqrt(w[~target].sum() / w[target].sum())
        clf = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            max_leaf_nodes=9,
            min_samples_leaf=18,
            l2_regularization=6,
            learning_rate=0.065,
            early_stopping=False,
            random_state=3510 + i,
        )
        with threadpool_limits(limits=2):
            clf.fit(x, target, sample_weight=w * np.where(target, multiplier, 1))
            tree = export(clf)
            if not np.allclose(
                guard.parent.probabilities(x[::79], tree),
                clf.predict_proba(x[::79])[:, 1],
                atol=1e-7,
            ):
                raise ValueError("Exported crease protection differs from training")
        weights.update({name + "_" + k: v for k, v in tree.items()})
    return weights


def score(rows, earlier, weights, previous):
    result = []
    for r in rows:
        ranking = earlier[r["id"]]["ranked"]
        risk, finish = guard.evidence(np.asarray(r["x"], np.float32), weights)
        qs = []
        for index, (a, p, f) in enumerate(zip(ranking, risk, finish, strict=True)):
            if (
                a["old"] != r["options"][index]["old"]
                or a["points"] != r["options"][index]["points"]
            ):
                raise ValueError("Training source and proposed lines differ")
            qs.append(
                {
                    **a,
                    "risk": p,
                    "finish": f,
                    "score": a["scores"][previous["scoreModes"][a["family"]]],
                }
            )
        result.append(guard.shortlist(qs, previous["rules"]))
    return result


def batch(rows):
    has = np.array([[q is not None for q in group] for group in rows]).T
    stats = np.array([[q["delta"] if q else [0] * 7 for q in group] for group in rows]).transpose(
        1, 0, 2
    )
    risk = np.array([q["risk"] if q else 2 for q, _, _ in rows])
    final = np.array([q["finish"] if q else -1 for _, q, _ in rows])
    near = np.array([q["finish"] if q else -1 for _, _, q in rows])

    def evaluate(rule):
        a = has[0] & (risk <= rule["risk"])
        c = ~a & has[2] & (near >= rule["continuation"])
        b = ~a & ~c & has[1] & (final >= rule["finish"])
        return int((a | b | c).sum()), sum(
            points[chosen].sum(0) for points, chosen in zip(stats, (a, b, c), strict=True)
        )

    return evaluate


def fit_guard():
    if (confirm.OUT / "drawing-seal.json").exists():
        raise ValueError("Confirmation drawings are sealed")
    rows = fit.load_rows("train") + fit.load_rows("additional")
    val = fit.load_rows("validation")
    scores = saved(fit.WORK / "scored-development.json.gz")
    pools = {split: {r["id"]: r for r in block} for split, block in scores.items()}
    for data, split in ((rows, "outOfTile"), (val, "validation")):
        if len(data) != len(pools[split]) or {r["id"] for r in data} != set(pools[split]):
            raise ValueError("Training roof mismatch")
    earlier, _ = guard.parent.registered()
    oof = []
    for tile in sorted({r["tile"] for r in rows}):
        w = learn([r for r in rows if r["tile"] != tile])
        oof.extend(score([r for r in rows if r["tile"] == tile], pools["outOfTile"], w, earlier))
    w = learn(rows)
    check = score(val, pools["validation"], w, earlier)
    evaluate = [batch(oof), batch(check)]
    baseline = fit.source.earlier.read(fit.OUT / "training-line-gaps-summary.json")[
        "measuredDevelopment"
    ]
    best = None
    for risk, finish, near in itertools.product(
        [-1, 0.10, 0.18, 0.28, 0.40, 0.55, 0.75, 1.0],
        [0.15, 0.22, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2.0],
        [0.1, 0.2, 0.35, 0.5, 0.7, 2.0],
    ):
        rule = dict(risk=risk, finish=finish, continuation=near)
        (nt, t), (nv, v) = [f(rule) for f in evaluate]

        def acceptable(d):
            hit, fp, full, tips, length, extra, _ = d
            return (
                hit >= 0
                and fp <= 0
                and full >= 0
                and tips >= 0
                and length >= -0.03
                and extra <= max(1.5, 2 * length)
            )

        if not all(acceptable(d) for d in (t, v)):
            continue
        # This trial explicitly protects matched branches. A setting that
        # loses as many earlier marks as v35 fails that training objective.
        if (
            t[-1] > max(0, baseline["outOfTile"]["delta"][-1] - 1)
            or v[-1] > baseline["validation"]["delta"][-1]
        ):
            continue
        # Give priority to continuous strokes that reproduce in both the
        # out-of-tile and independent calibration drawings. Count lost marks.
        value = (
            8 * min(t[2], v[2])
            + 2 * min(t[3], v[3])
            + fit.utility(v)
            + 0.22 * fit.utility(t)
            - 0.3 * (t[-1] + v[-1])
        )
        key = (round(value, 6), -(nt + nv), risk, finish, near)
        if best is None or key > best[0]:
            best = (key, rule, nt, t, nv, v)
    _, rule, nt, t, nv, v = best
    np.savez_compressed(guard.WEIGHTS, **w)
    report = dict(
        trainingRoofs=len(rows),
        validationRoofs=len(val),
        prior=fit.digest(guard.parent.CARD),
        rules=rule,
        outOfTile=dict(changed=nt, delta=t.round(4).tolist()),
        calibration=dict(changed=nv, delta=v.round(4).tolist()),
        deltaFields=fit.source.earlier.read(fit.OUT / "training.json")["deltaFields"],
    )
    atomic_json(confirm.OUT / "training.json", report)
    atomic_json(
        guard.CARD,
        dict(
            version=guard.VERSION,
            code=fit.digest(guard.__file__),
            weights=fit.digest(guard.WEIGHTS),
            previous=fit.digest(guard.parent.CARD),
            training=fit.digest(confirm.OUT / "training.json"),
            rules=rule,
        ),
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    fit_guard()

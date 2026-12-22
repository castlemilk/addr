"""Learn the right span from complete and damaged roofs, calibrating on other buildings."""

from collections import Counter
from pathlib import Path

import numpy as np
from shapely import Polygon, from_wkt
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier

from .. import roof_cover_spans as model
from . import collect_cover_spans as collect
from . import span_inputs as raw
from .reserve_cover_spans import CACHE, OUT, PIN, data, digest, jobs, old, write
from .train_lower_returns import numeric


def examples(group):
    if group not in data.DEV:
        raise ValueError("Development only")
    stats = Counter()
    cases = []
    inputs = []
    examples = []
    for j in jobs(group):
        src, near, _ = data.inputs(j)
        targets = data.prev.labels(j[1], j[2])
        priors = raw.prior(j) if group == "validation" else [None] * len(src)
        for a, t, r, b in zip(src, targets, collect.load(j), priors, strict=True):
            uid = a["uid"]
            if not (uid == t["uid"] == r["uid"] and a["sha"] == r["sha"]):
                raise ValueError("Different roof")
            inputs.append(dict(uid=uid, sha=a["sha"], tile=j[1]))
            if r["registered"]:
                stats["registeredTrials"] += 1
            stats[t["kind"]] += 1
            p = from_wkt(a["p"])
            ref = from_wkt(t["reference"])
            miss = ref.difference(p)
            lo = len(examples)
            hits = allowed = 0
            for q in r["options"]:
                part = Polygon(q["part"])
                area = Polygon(q["outline"]).area - p.area
                hit = part.intersection(miss).area if not miss.is_empty else 0
                precision = min(1.0, hit / max(area, 0.01))
                recall = hit / max(miss.area, 0.01)
                ok = precision >= 0.65 and recall >= 0.65
                restricted = q["clearance"] not in ("remote", "clear")
                stats["positive"] += ok
                stats["nearby"] += restricted
                hits += ok
                allowed += ok and model.eligible(q)
                examples.append((q, uid, precision, recall, ok, restricted))
            if hits:
                stats["withMatch"] += 1
                stats["withClearMatch"] += allowed > 0
            cases.append((uid, slice(lo, len(examples)), b))
    stats["unique"] = len({a["uid"] for a in inputs})
    stats["roofsWithProposals"] = len({x[1] for x in examples})
    stats["proposals"] = len(examples)
    print(group, dict(stats), flush=True)
    return examples, cases, inputs, stats


def forest(rows):
    x = np.asarray([r[0]["x"] for r in rows], "f4")
    p, r, good, blocked = np.array([row[2:] for row in rows]).T
    # A high precision, partly covered shape should outrank a large wrong section.
    y = (0.56 * good + 0.30 * p + 0.14 * np.minimum(p, r)) * (1 - 0.9 * blocked)
    counts = Counter(q[1] for q in rows)
    w = np.array([1 / np.sqrt(counts[q[1]]) for q in rows])
    estimator = ExtraTreesRegressor(
        n_estimators=192,
        min_samples_leaf=2,
        max_features=0.40,
        max_depth=18,
        random_state=1641,
        n_jobs=4,
    )
    estimator.fit(x, y, sample_weight=w * (1 + 3 * good + 0.35 * blocked))
    weights = numeric(estimator)
    np.testing.assert_allclose(
        estimator.predict(x[::13]), model.parent.tree_predict(x[::13], weights)
    )
    return weights


def boost(rows):
    """Fit harder competing spans. Export the numeric decision trees without pickle."""
    x = np.array([q[0]["x"] for q in rows], "f4")
    p, r, good, blocked = np.array([row[2:] for row in rows]).T
    y = (good > 0) & (blocked == 0)
    # Compete against both neighbours and plausible wrong attachments on the same roof.
    weights = 1 + np.minimum(p, r) + 5 * y
    est = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=10,
        learning_rate=0.07,
        min_samples_leaf=14,
        l2_regularization=1.5,
        early_stopping=False,
        random_state=113,
    )
    est.fit(x, y, sample_weight=weights)
    trees = {
        key: [] for key in ("root", "depth", "left", "right", "threshold", "value", "feature")
    }
    start = 0
    for pack in est._predictors:
        node = pack[0].nodes
        trees["root"].append(start)
        trees["depth"].append(node["depth"].max())
        for k in ("left", "right"):
            trees[k].extend(np.where(node["is_leaf"], -1, node[k].astype(int) + start))
        trees["value"].extend(node["value"] * est.n_iter_ + est._baseline_prediction[0, 0])
        trees["feature"].extend(node["feature_idx"])
        trees["threshold"].extend(node["num_threshold"])
        start += len(node)
    out = {
        k: np.asarray(v, dtype="f8" if k in ("threshold", "value") else "i4")
        for k, v in trees.items()
    }
    out["logistic"] = np.array([1])
    expected = est.predict_proba(x[::4])[:, 1]
    np.testing.assert_allclose(expected, model.predict([q[0] for q in rows[::4]], out), atol=1e-7)
    return out


def evaluate(rows, cases, scores, cut):
    changes = []
    for uid, sl, result in cases:
        if not model.available(result):
            continue
        q = rows[sl]
        ix = model.choose([x[0] for x in q], scores[sl], cut, result.get("sectionReview"))
        if ix is not None:
            _, _, precision, recall, ok, _ = q[ix]
            changes.append((float(scores[sl][ix]), uid[:11], ok, precision, recall))
    changes.sort(reverse=True)
    return dict(
        cut=float(cut),
        n=len(changes),
        correct=sum(int(x[2]) for x in changes),
        false=sum(int(r[3] < 0.65) for r in changes),
    ), changes


def calibrate(rows, cases, weights):
    scores = model.predict([q[0] for q in rows], weights)
    valid = []
    for _uid, sl, b in cases:
        if model.available(b):
            valid.extend(
                float(v)
                for row, v in zip(rows[sl], scores[sl], strict=True)
                if v >= 0.04 and model.eligible(row[0]) and model.supported(row[0])
            )
    points = sorted(set([0.04, *valid, 1.01]))
    trials = []
    for v in points:
        entry, changes = evaluate(rows, cases, scores, v)
        trials.append(entry)
    strict = max(
        [r for r in trials if not r["false"]], key=lambda r: (r["correct"], -r["n"], r["cut"])
    )
    # Centre the threshold between the lowest successful choice and highest excluded score.
    if strict["n"]:
        i = points.index(strict["cut"])
        cut = (points[i - 1] + points[i]) / 2 if i else points[i]
        new, _ = evaluate(rows, cases, scores, cut)
        if not new["false"] and new["correct"] == strict["correct"]:
            strict = new
    relaxed = max(
        [r for r in trials if r["n"] <= len(cases) * 0.01],
        key=lambda r: (r["correct"], -r["false"], -r["n"], r["cut"]),
    )
    _, sample = evaluate(rows, cases, scores, 0.10)
    print("validation", strict, relaxed, flush=True)
    for entry in sample[:6]:
        print(entry, flush=True)
    return strict, relaxed, trials


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Already locked")
    fit, _, a, training = examples("fit")
    dev, cases, b, validation = examples("validation")
    seen = {k: set() for k in ("tiles", "photos", "ids")}
    for entries in (a, b):
        old.parent.last.base.first.check_split(entries, seen)
    trials = {}
    variants = {}
    for learner in (forest, boost):
        key = learner.__name__
        bundle = learner(fit)
        op, trial, curve = calibrate(dev, cases, bundle)
        trials[key] = dict(operating=op, experimental=trial)
        write(CACHE / (key + "-curve.json"), curve)
        variants[key] = bundle
    name = max(
        trials,
        key=lambda k: (
            trials[k]["operating"]["correct"],
            trials[k]["experimental"]["correct"],
            -trials[k]["experimental"]["false"],
        ),
    )
    op, trial = trials[name].values()
    print("Selected", name, op, trial)
    weights = variants[name]
    file = OUT / "spans.npz"
    np.savez_compressed(file, **weights)
    with np.load(file, allow_pickle=False) as checked:
        for key, tensor in weights.items():
            np.testing.assert_array_equal(checked[key], tensor)
    write(
        OUT / "fit.json",
        dict(
            parent=PIN,
            selector=name,
            variants=trials,
            operating=op,
            experimental=trial,
            training=training,
            validation=validation,
            weights=digest(file),
            policy=digest(Path(model.__file__)),
            trainer=digest(Path(__file__)),
            search=digest(Path(model.search.__file__)),
            features={g: [digest(collect.file(j)) for j in jobs(g)] for g in data.DEV},
            calibrationParents=[digest(raw.file(j)) for j in jobs("validation")],
            **{k: sorted(v) for k, v in seen.items()},
        ),
    )


if __name__ == "__main__":
    train()

"""Train and calibrate only on the development roofs. Compare mixtures on the same proposals."""

from pathlib import Path

import numpy as np
from shapely import from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_surface_edges as model
from . import collect_surface_edges as photos
from .reserve_surface_edges import OUT, bank, data, jobs, last, write
from .score_lower_sections import measure
from .train_lower_returns import numeric


def collect(group):
    if group not in data.DEV:
        raise ValueError("Training and validation only")
    cases = []
    records = []
    meta = dict(ids=set(), photos=set(), tiles=set())
    for j in jobs(group):
        meta["tiles"].add(j[1])
        inputs = data.inputs(j)[0]
        targets = data.prev.labels(j[1], j[2])
        for a, r, o, t in zip(inputs, bank.load(j), photos.load(j), targets, strict=True):
            if not (a["uid"] == r["uid"] == t["uid"] and a["sha"] == r["sha"]):
                raise ValueError("Misaligned input")
            meta["ids"].add(a["uid"])
            meta["photos"].add(a["sha"])
            if not o:
                continue
            p = from_wkt(a["p"])
            ref = from_wkt(t["reference"])
            begin = len(records)
            for q, m in zip(r["parts"], o, strict=True):
                s = measure(p, ref, m["fit"] or q, data.G, [])
                hit = s["matchedM2"]
                precision = hit / max(0.01, hit + s["excessM2"])
                recall = hit / max(0.01, hit + s["missingM2"])
                records.append((q, m, s, precision, recall))
            cases.append((a["uid"], slice(begin, len(records))))
    return records, cases, meta


def report(choices, threshold):
    items = [s for _, score, s in choices if score >= threshold]
    return dict(
        threshold=float(threshold),
        drawn=len(items),
        **{k: sum(r[k] for r in items) for k in ("recovered", "false", "matchedM2", "excessM2")},
    )


def compare(train, validation, cases):
    def layer(rows):
        return np.asarray([model.features(q, m) for q, m, *_ in rows], "f4")

    precision, recall = np.array([r[-2:] for r in train]).T
    both = np.minimum(precision, recall)
    good = both >= 0.65
    y = 0.42 * good + 0.38 * precision + 0.20 * both
    forest = ExtraTreesRegressor(
        n_estimators=288,
        min_samples_leaf=2,
        max_depth=16,
        max_features=0.28,
        n_jobs=2,
        random_state=731,
    )
    forest.fit(layer(train), y, sample_weight=1 + 2 * good)
    weights = numeric(forest)
    x = layer(validation)
    v = model.tree_predict(x, weights)
    np.testing.assert_allclose(forest.predict(x), v)

    geometry = np.array([model.geometry(q, m) for q, m, *_ in validation], "f4")
    with np.load(last.OUT / "selector.npz", allow_pickle=False) as raw:
        base = model.tree_predict(geometry, dict(raw))

    trials = []
    for blend in (0, 0.15, 0.3, 0.5, 0.75, 1):
        estimates = (1 - blend) * base + blend * v
        choices = []
        for uid, sl in cases:
            rows = validation[sl]
            i = model.select([r[0] for r in rows], [r[1] for r in rows], estimates[sl], 0)
            if i is not None:
                choices.append((uid, float(estimates[sl][i]), rows[i][2]))
        choices.sort(key=lambda r: -r[1])
        # Lock the widest margin that retains the most correct buildings with no false addition.
        wrong = max([s for _, s, r in choices if r["false"]] + [0.2])
        useful = [s for _, s, r in choices if r["recovered"] and s > wrong]
        last_hit = min(useful, default=1.0)
        threshold = (wrong + last_hit) / 2
        row = dict(blend=blend, margin=last_hit - wrong, **report(choices, threshold))
        print(row)
        trials.append(row)

    def merit(t):
        return (t["recovered"], t["margin"], t["matchedM2"] - 2 * t["excessM2"])

    chosen = max(trials, key=merit)
    return weights, dict(trials=trials, chosen=chosen)


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Preserve frozen experiment")
    last.verify()
    fit, _, a = collect("fit")
    val, cases, b = collect("validation")
    if any(a[k] & b[k] for k in a):
        raise ValueError("Split overlap")
    weights, meta = compare(fit, val, cases)
    if not meta["chosen"]["recovered"] or meta["chosen"]["false"]:
        raise ValueError("No clean threshold")
    path = OUT / "contact.npz"
    np.savez_compressed(path, **weights)
    write(
        OUT / "fit.json",
        dict(
            **meta,
            model=last.digest(path),
            policy=last.digest(Path(model.__file__)),
            filters=last.digest(Path(model.filters.__file__)),
            trainer=last.digest(Path(__file__)),
            prior=last.digest(last.LOCK),
            fit=len(a["ids"]),
            validation=len(b["ids"]),
            records=len(fit),
            validRecords=len(val),
            positives=sum(bool(x[2]["recovered"]) for x in fit),
            validPositives=sum(bool(x[2]["recovered"]) for x in val),
            **{k: sorted(a[k] | b[k]) for k in a},
        ),
    )


if __name__ == "__main__":
    train()

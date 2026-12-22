"""Learn surface support on geographically separate buildings. No target tile participates."""

from pathlib import Path

import numpy as np
from shapely import from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_surface_parts as model
from . import collect_surface_parts as bank
from .collect_surface_parts import OUT, data, digest, write
from .score_lower_sections import measure
from .train_lower_returns import numeric


def collect(group):
    if group not in data.DEV:
        raise ValueError("Training and calibration tiles only")
    fields = []
    scores = []
    cases = []
    meta = dict(ids=set(), photos=set(), tiles=set())
    for job in bank.jobs(group):
        meta["tiles"].add(job[1])
        inputs = data.inputs(job)[0]
        labels = data.prev.labels(job[1], job[2])
        for a, r, t in zip(inputs, bank.load(job), labels, strict=True):
            if not (r["uid"] == a["uid"] == t["uid"] and r["sha"] == a["sha"]):
                raise ValueError("Wrong building")
            meta["ids"].add(r["uid"])
            meta["photos"].add(r["sha"])
            rows = r["parts"]
            if not rows:
                continue
            p = from_wkt(a["p"])
            ref = from_wkt(t["reference"])
            start = len(fields)
            for q in rows:
                fields.append(model.features(q))
                m = measure(p, ref, q, data.G, [])
                hit = m["matchedM2"]
                scores.append(
                    [
                        hit / max(0.01, hit + m["excessM2"]),
                        hit / max(0.01, hit + m["missingM2"]),
                        hit,
                        m["excessM2"],
                    ]
                )
            cases.append((a["uid"], rows, slice(start, len(fields))))
    return np.array(fields, "f4"), np.array(scores), cases, meta


def outcomes(scores, cases, pred):
    choices = []
    for uid, rows, sl in cases:
        j = model.choose(rows, pred[sl], 0)
        if j is None:
            continue
        i = sl.start + j
        a, b, hit, excess = scores[i]
        choices.append(
            dict(
                id=uid[:11],
                value=float(model.priority(rows[j], pred[i])),
                recovered=bool(min(a, b) >= 0.65),
                false=bool(a < 0.65),
                matched=hit,
                excess=excess,
            )
        )
    return sorted(choices, key=lambda r: -r["value"])


def grade(choices, t):
    take = [r for r in choices if r["value"] >= t]
    return dict(
        threshold=float(t),
        drawn=len(take),
        **{k: sum(r[k] for r in take) for k in ("recovered", "false", "matched", "excess")},
    )


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Preserve frozen model")
    x, y, _, fit = collect("fit")
    test, levels, cases, val = collect("validation")
    if any(fit[k] & val[k] for k in fit):
        raise ValueError("Contaminated calibration")
    good = y[:, :2].min(1) >= 0.65
    print(
        "fit",
        len(x),
        int(good.sum()),
        "validation",
        len(test),
        int((levels[:, :2].min(1) >= 0.65).sum()),
    )
    target = 0.46 * good + 0.36 * y[:, 0] + 0.18 * y[:, :2].min(1)
    net = ExtraTreesRegressor(
        n_estimators=280,
        max_features=0.36,
        max_depth=15,
        min_samples_leaf=2,
        n_jobs=2,
        random_state=718,
    )
    net.fit(x, target, sample_weight=1 + 2 * good)
    weights = numeric(net)
    pred = model.tree_predict(test, weights)
    np.testing.assert_allclose(pred, net.predict(test))
    choices = outcomes(levels, cases, pred)
    for c in choices[:16]:
        print(
            c["id"],
            round(c["value"], 3),
            int(c["recovered"]),
            int(c["false"]),
            round(c["matched"], 2),
            round(c["excess"], 2),
        )
    grid = [grade(choices, t) for t in np.arange(0.15, 0.96, 0.025).round(4)]
    clean = [r for r in grid if not r["false"]]
    if not clean or max(r["recovered"] for r in clean) == 0:
        raise ValueError("No clean calibration range")

    def objective(r):
        return r["recovered"], r["matched"] - 2 * r["excess"]

    best = max(map(objective, clean))
    middle = float(np.median([r["threshold"] for r in clean if objective(r) == best]))
    chosen = grade(choices, middle)
    if chosen["false"] or objective(chosen) != best:
        raise ValueError("Inconsistent threshold")
    np.savez_compressed(OUT / "selector.npz", **weights)
    write(
        OUT / "training.json",
        dict(
            train=len(fit["ids"]),
            validation=len(val["ids"]),
            tilesFit=len(fit["tiles"]),
            tilesValidation=len(val["tiles"]),
            rows=len(x),
            positive=int(good.sum()),
            calibrationRows=len(test),
            grid=grid,
            chosen=chosen,
            model=digest(OUT / "selector.npz"),
            trainer=digest(Path(__file__)),
            policy=digest(Path(model.__file__)),
            detector=digest(Path(bank.model.__file__)),
            **{k: sorted(fit[k] | val[k]) for k in fit},
        ),
    )
    print("chosen", chosen)


if __name__ == "__main__":
    train()

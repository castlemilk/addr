"""Train a local proposal ranker and select its cutoff on separate roof IDs."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_eave_decision as decision
from . import collect_eave_alternatives as bank
from .prepare_eave_alternatives import CACHE, OUT, digest, parent, read, save, verify_parent
from .train_lower_returns import numeric

FILE = OUT / "returns.npz"


def inputs():
    return dict(
        data=bank.signature(),
        learner=digest(Path(__file__)),
        decision=digest(Path(decision.__file__)),
        parent=digest(parent.LOCK),
        export=digest(Path(numeric.__code__.co_filename)),
    )


def cases(group):
    index = read(parent.FIRST / "fit.json")[group]
    grouped = {item["tile"] for item in index}
    data = []
    hashes = {}
    for tile in sorted(grouped):
        path = CACHE / (group + "-" + tile + ".json")
        sub = read(path)
        if sub["inputs"] != bank.signature():
            raise ValueError("Stale measurements")
        if {r["uid"] for r in sub["rows"]} != {r["uid"] for r in index if r["tile"] == tile}:
            raise ValueError("Different roofs")
        hashes[tile] = digest(path)
        data.extend(sub["rows"])
    return data, hashes


def fit(rows):
    x, y, w = [], [], []
    for row in rows:
        for candidate in row["candidates"]:
            x.append(candidate["x"])
            err = candidate["error"]
            improvement = row["start"] - err
            y.append(float(err <= 0.35 and improvement > 0.10))
            w.append(2 if row["kind"] == "clean" else 1)
    learner = ExtraTreesRegressor(
        n_estimators=48,
        max_features=0.50,
        max_depth=11,
        min_samples_leaf=12,
        random_state=bank.SEED,
        n_jobs=3,
    )
    learner.fit(np.asarray(x, dtype="f4"), np.array(y), sample_weight=np.asarray(w))
    return learner, dict(options=len(x), positive=sum(y), n=len(rows), seed=bank.SEED)


def compare(rows, t):
    scores = {}
    for kind in ("clean", "shift", "small", "one"):
        chosen = []
        for r in rows:
            if r["kind"] != kind:
                continue
            which, _ = decision.select(r["status"], r["candidates"], t)
            error = (
                r["trial"]
                if which == "trial"
                else r["start"]
                if which == "hold"
                else r["candidates"][which]["error"]
            )
            chosen.append((r["start"], r["prior"], r["trial"], error))
        a, b, c, d = np.array(chosen).T
        scores[kind] = dict(
            n=len(a),
            within=[int((p <= 0.35).sum()) for p in (a, b, c, d)],
            harmful=int((d > a + 0.01).sum()),
            lost=int(((c <= 0.35) & (d > 0.35)).sum()),
            mean=float(d.mean()),
            moves=int((abs(d - a) > 0.01).sum()),
        )
    cost = sum(k["within"][-1] - 4 * k["harmful"] - 2 * k["lost"] for k in scores.values())
    return dict(cutoff=t, results=scores, utility=cost - 10 * scores["clean"]["harmful"])


def load():
    info = read(OUT / "fit.json")
    if info["inputs"] != inputs() or digest(FILE) != info["weights"]:
        raise ValueError("Unverified selector")
    with np.load(FILE, allow_pickle=False) as f:
        return dict(f), info["selected"]["cutoff"]


def train():
    verify_parent()
    if any(f.exists() for f in (FILE, OUT / "locked.json", OUT / "fit.json")):
        raise ValueError("Retain the prior fit")
    train_rows, ts = cases("fit")
    val_rows, vs = cases("validation")
    if set(ts) & set(vs) or {v["uid"] for v in train_rows} & {v["uid"] for v in val_rows}:
        raise ValueError("Split leakage")
    model, counts = fit(train_rows)
    weights = numeric(model)
    samples = [c for r in val_rows for c in r["candidates"]]
    scores = decision.predict(samples, weights)
    np.testing.assert_allclose(
        scores, model.predict(np.asarray([r["x"] for r in samples], dtype="f4")), atol=1e-7
    )
    for r, score in zip(samples, scores, strict=True):
        r["score"] = float(score)
    cheap = compare(val_rows, None)
    grid = [
        compare(val_rows, t)
        for t in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9)
    ]
    best = max(grid, key=lambda c: (c["utility"], c["cutoff"]))
    np.savez_compressed(FILE, **weights)
    save(
        OUT / "fit.json",
        dict(
            inputs=inputs(),
            weights=digest(FILE),
            fit=counts,
            development=ts,
            validation=vs,
            parity=len(scores),
            simple=cheap,
            grid=grid,
            selected=best,
        ),
    )
    print(counts, cheap, best)
    load()


if __name__ == "__main__":
    train()

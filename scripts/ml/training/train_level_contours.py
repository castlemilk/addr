"""Fit topology and return scores. Set veto thresholds using separate intact and damaged roofs."""

import pickle

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from . import edges_level_contours as edges
from . import samples_level_contours as samples
from .reserve_level_contours import OUT, ROOT, WORK, digest, read, seal

MODEL = ROOT / "levels.pkl"
FIT = OUT / "fit.json"


def outcome(q):
    if "good" in q:
        return q["good"], q["bad"]
    return q["precision"] >= 0.88 and q["hit"] > 0.25, q["precision"] < 0.65 or q["loss"] > 0.01


def veto(name, x):
    if name == "slide":
        # Require aggregate signal improvement and evidence at both ends. No competing roof.
        if x[5] < 0.07:
            return "weak improvement"
        if min(x[17] + 0.2 * x[18], x[28] + 0.2 * x[29]) < 0.055:
            return "weak return"
        if x[0] > 0 and x[8] > 0.30:
            return "other building"
        if x[0] < 0 and x[12] > 0.32:
            return "occluded cut"
    else:
        if x[-4] > 0.10:
            return "other building"
        if x[0] and x[3] >= 3 and x[4] < 0.91 and x[5] >= 0.48 and x[6] > 0.98 and x[-5] > 0.50:
            return None
        if x[-6] < 0.68 or x[15] + x[17] < 0.58:
            return "weak surface"
        if not x[0] and (x[5] < 0.76 or x[4] < 0.79):
            return "weak contact"
    return None


def fit(name, block):
    props = [p for r in block["train"] for p in r["proposals"]]
    x = np.asarray([p["x"] for p in props])
    y = np.asarray([outcome(p)[0] for p in props])
    w = [1.0 if hit else (2.4 if outcome(p)[1] else 0.8) for hit, p in zip(y, props, strict=True)]
    model = ExtraTreesClassifier(
        n_estimators=192, min_samples_leaf=3, max_features=0.45, random_state=81247, n_jobs=2
    )
    model.fit(x, y, sample_weight=w)
    model.n_jobs = 1
    cases = block["calibration"]
    probs = iter(model.predict_proba([p["x"] for r in cases for p in r["proposals"]])[:, 1])
    scored = [[(float(next(probs)), q) for q in r["proposals"]] for r in cases]

    def result(t, strict):
        good = bad = changed = stable = 0
        ids = set()
        for r, opts in zip(cases, scored, strict=True):
            selected = max(
                ((s, q) for s, q in opts if s >= t and (not strict or not veto(name, q["x"]))),
                key=lambda z: z[0],
                default=None,
            )
            if selected is None:
                continue
            hit, err = outcome(selected[1])
            good += int(hit)
            bad += int(err)
            changed += 1
            stable += int(r["task"] == "intact")
            if hit:
                ids.add(r["id"])
        return dict(
            threshold=t,
            good=good,
            bad=bad,
            changed=changed,
            changedIntact=stable,
            positiveBuildings=len(ids),
        )

    table = [result(t / 100, True) for t in range(60, 102)]
    # Do not fit a perfect separation to a handful of samples. Require a safety margin on top.
    safe = min(t["threshold"] for t in table if not t["bad"] and not t["changedIntact"])
    threshold = round(max(0.86, min(1.01, safe + 0.04)), 2)
    info = dict(
        n=len(props),
        width=x.shape[1],
        positive=int(y.sum()),
        validation=len(cases),
        raw=result(0.5, False),
        strict=result(threshold, True),
        sweep=table,
    )
    print(name, info["raw"], info["strict"])
    return model, info


def main():
    a = read(WORK / "samples.json")
    b = read(WORK / "slides.json")
    if a["files"] != samples.files() or b["source"] != digest(edges.__file__):
        raise ValueError("Rebuild exposures")
    if {r["src"] for r in a["train"]} & {r["src"] for r in a["calibration"]}:
        raise ValueError("Contamination")
    models = {}
    info = {}
    for name, block in [("grow", a), ("slide", b)]:
        models[name], info[name] = fit(name, block)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(models, protocol=5))
    else:
        from sklearn.utils.validation import check_is_fitted

        existing = reload()[0]
        for k, m in models.items():
            check_is_fitted(existing[k])
            if not np.array_equal(m.feature_importances_, existing[k].feature_importances_):
                raise ValueError("Model drift")
    files = [MODEL, WORK / "samples.json", WORK / "slides.json", __file__, edges.__file__]
    seal(
        FIT,
        dict(models=info, files={**a["files"], **{str(f): digest(f) for f in files}}, seed=81247),
    )


def reload():
    meta = read(FIT)
    for path, sha in meta["files"].items():
        if digest(path) != sha:
            raise ValueError(path)
    return pickle.loads(MODEL.read_bytes()), {
        k: r["strict"]["threshold"] for k, r in meta["models"].items()
    }


if __name__ == "__main__":
    main()

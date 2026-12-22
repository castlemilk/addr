"""Learn which direction drains across a bank of repeating bays on fitting roofs."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from ..parallel_roof_bays import bank_features
from . import first_valley_sources as data
from .fit_roof_shapes import arrays
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write


def fit():
    X = []
    Y = []
    weights = []
    for r in data.population("train"):
        uid = r["id"]
        with np.load(data.WORK / "appearance" / (uid + ".npz")) as d:
            bf, y = d["bf"], d["by"]
        if not len(bf):
            continue
        ref = survey_lines(r, "valley")
        size = np.linalg.norm(ref[:, 1] - ref[:, 0], axis=1)
        dirs = (ref[:, 1] - ref[:, 0]) / np.maximum(size[:, None], 1.0e-6)
        for mask, features in bank_features(bf):
            normal = bf[np.flatnonzero(mask)[0], 2:4]
            hits = (abs(dirs @ normal) < 0.12) & (size >= 5)
            # The survey must actually contain parallel concave creases at different positions.
            twins = ref[hits].mean(1) @ normal
            repeated = len(twins) >= 2 and np.ptp(twins) > 1.6
            role = bool(y[mask].any())
            # Missing camera-to-survey alignment gives no sign verdict for this bank.
            X.append(features)
            Y.append([repeated, role])
            weights.append(6.0 if role else 2.0 if repeated else 1.0)
    reg = ExtraTreesRegressor(
        n_estimators=96,
        min_samples_leaf=2,
        max_depth=13,
        max_features=0.68,
        bootstrap=True,
        random_state=36042,
        n_jobs=4,
    )
    reg.fit(X, Y, sample_weight=weights)
    dst = data.WORK / "bay-groups.npz"
    np.savez_compressed(dst, **arrays(reg))
    card = read(data.WORK / "fit.json")
    card.update(
        groupWeights=digest(dst),
        trainingBayGroups=len(X),
        surveyedParallelGroups=int(np.asarray(Y)[:, 0].sum()),
    )
    write(data.WORK / "fit.json", card)
    print(len(X), np.sum(Y, axis=0), flush=True)


if __name__ == "__main__":
    fit()

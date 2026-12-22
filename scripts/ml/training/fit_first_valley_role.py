"""Learn valley versus crest appearance conditional on seeing a physical fold."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import first_valley_sources as data
from .fit_roof_shapes import arrays
from .validate_valley_geographies import digest, read, write


def fit():
    X = []
    Y = []
    W = []
    for row in data.population("train"):
        uid = row["id"]
        with np.load(data.WORK / "appearance" / (uid + ".npz")) as d:
            x = d["x"]
            y = d["y"]
        if not len(x):
            continue
        yes = y[:, 0] > 0
        # Each site contributes comparable training weight. Keep the observed negatives on
        # roofs without valleys and balance crests against concave seams within positive sites.
        w = np.where(yes, 8.0 / max(1, yes.sum()), 4.0 / max(1, (~yes).sum()))
        X.append(x)
        Y.append(y)
        W.append(w)
        with np.load(data.WORK / "bank/train" / (uid + ".npz")) as d:
            nx, ny = d["x"], d["y"]
            if len(nx):
                ii = np.argsort(-nx[:, 12 + 2], kind="stable")[:12]
                X.append(nx[ii])
                Y.append(ny[ii])
                W.append(np.full(len(ii), 0.5 / len(ii)))
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    reg = ExtraTreesRegressor(
        n_estimators=128,
        min_samples_leaf=4,
        max_depth=18,
        max_features=0.65,
        bootstrap=True,
        random_state=36119,
        n_jobs=6,
    )
    reg.fit(X, Y, sample_weight=np.concatenate(W))
    dst = data.WORK / "role.npz"
    np.savez_compressed(dst, **arrays(reg))
    card = read(data.WORK / "fit.json")
    card.update(
        roleWeights=digest(dst),
        roleTrainingExamples=len(X),
        roleMatchedTrainingExamples=int(Y[:, 0].sum()),
    )
    write(data.WORK / "fit.json", card)
    print(len(X), int(Y[:, 0].sum()), flush=True)


if __name__ == "__main__":
    fit()

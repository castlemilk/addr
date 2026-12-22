"""Fit the conditional angle and endpoint ranking for alternatives on one visible crease."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import wing_junction_choice as model
from .. import wing_valley_spans as old
from . import calibrate_wing_junction_choice as cal
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, write
from .train_wing_junction_choice import WORK, labels


def train():
    xx = []
    yy = []
    regions = []
    weights = []
    for row in cal.rows():
        refs = np.asarray(row["valley"] + row["shortValley"]).reshape(-1, 2, 2)
        file = cal.BANK / (row["id"] + ".npz")
        if not len(refs) or not file.is_file():
            continue
        with np.load(file) as f:
            p = f["p"]
            x = f["x"][: len(p)]
        y, group = labels(p, refs, groups=True)
        allowed = np.flatnonzero(group >= 0)
        if not len(allowed):
            continue
        p = p[allowed]
        ref = refs[group[allowed]]
        dot = abs((model.axes(p)[0] * model.axes(ref)[0]).sum(1)).clip(0, 1)
        angle = np.degrees(np.arccos(dot))
        gap = np.minimum(
            np.linalg.norm(p - ref, axis=2).max(1), np.linalg.norm(p - ref[:, ::-1], axis=2).max(1)
        )
        # A long aligned fragment can still end at the wrong junction. Learn both errors separately.
        target = np.column_stack(
            (np.exp(-0.5 * (angle / 4.5) ** 2), np.exp(-0.5 * (gap / 0.48) ** 2))
        )
        xx.append(x[allowed])
        yy.append(target)
        w = np.zeros(len(p))
        for j in np.unique(group[allowed]):
            k = group[allowed] == j
            w[k] = 1 / np.sqrt(k.sum())
        weights.append(w)
        regions.extend([cal.prior.region(row["region"])] * len(p))
    x, y, w, regions = (
        np.concatenate(xx),
        np.concatenate(yy),
        np.concatenate(weights),
        np.array(regions),
    )
    for tile in [*sorted(set(regions)), "release"]:
        keep = regions != tile
        f = ExtraTreesRegressor(
            n_estimators=72,
            max_depth=10,
            min_samples_leaf=9,
            max_features=0.82,
            n_jobs=6,
            random_state=11502,
        )
        f.fit(x[keep], y[keep], sample_weight=w[keep])
        pack = arrays(f)
        np.testing.assert_allclose(f.predict(x[:75]), old.estimates(x[:75], pack), atol=1e-6)
        np.savez_compressed(WORK / ("alignment-" + tile + ".npz"), **pack)
    write(
        WORK / "alignment-training.json",
        dict(
            nearbyPairs=len(x),
            roofs=len(xx),
            regions=sorted(set(regions)),
            weights=digest(WORK / "alignment-release.npz"),
        ),
    )


if __name__ == "__main__":
    train()

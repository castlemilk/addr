"""Fit whole-roof valley presence from raw aerial and eave evidence, independent of line ranks."""

import numpy as np
from shapely.geometry import Point, Polygon
from sklearn.ensemble import ExtraTreesRegressor

from ..first_valley_junctions import roof_evidence
from . import first_valley_sources as data
from .fit_roof_shapes import arrays
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write


def fit():
    X = []
    Y = []
    for r in data.population("train"):
        uid = r["id"]
        with (
            np.load(data.WORK / "bank/train" / (uid + ".npz")) as b,
            np.load(data.WORK / "appearance" / (uid + ".npz")) as a,
        ):
            vec = roof_evidence(b["x"], a["bf"])
        if vec is None:
            continue
        ref = survey_lines(r, "valley")
        g = r["metresPerPixel"]
        p = Polygon(r["eave"]["ring"], r["eave"]["holes"])
        full = [
            span
            for span in ref
            if np.linalg.norm(span[1] - span[0]) > 5
            and max(p.boundary.distance(Point(i / g)) for i in span) * g < 0.75
        ]
        X.append(vec)
        Y.append([bool(len(ref)), bool(len(full))])
    regr = ExtraTreesRegressor(
        n_estimators=112,
        max_depth=14,
        min_samples_leaf=4,
        max_features=0.74,
        random_state=36122,
        n_jobs=6,
    )
    regr.fit(X, Y)
    file = data.WORK / "presence.npz"
    np.savez_compressed(file, **arrays(regr))
    report = read(data.WORK / "fit.json")
    report.update(presenceWeights=digest(file), presenceTrainingRoofs=len(X))
    write(data.WORK / "fit.json", report)


if __name__ == "__main__":
    fit()

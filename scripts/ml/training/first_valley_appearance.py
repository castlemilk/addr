"""Fit concave versus convex seam appearance on original photographs from fitting tiles."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.affinity import scale
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from sklearn.ensemble import ExtraTreesRegressor

from .. import first_valley_junctions as model
from .. import intersecting_pitch_evidence as geom
from .. import parallel_roof_bays as bays
from .. import wing_valley_spans as wings
from ..roof_terrace_evidence import RoofImage
from . import first_valley_sources as data
from .fit_roof_shapes import arrays
from .terrace_rim_learning import reference_pairs
from .train_first_valley import split_rosters
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import endpoint_gaps, survey_lines
from .validate_valley_geographies import digest, write


def augmented(row):
    uid = row["id"]
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    path = Path(row["image"]["path"])
    if digest(path) != row["image"]["sha256"]:
        raise ValueError("Changed training photo")
    photo = Image.open(path).convert("RGB")
    view = RoofImage(photo, roof, g)
    shape = orient(scale(roof, xfact=g, yfact=g, origin=(0, 0)), sign=1)
    rim = np.concatenate(
        [
            np.stack([r.coords[:-1], r.coords[1:]], axis=1)
            for r in (shape.exterior, *shape.interiors)
        ]
    )
    edges = wings.image_edges(view, g)
    _, nodes = geom.observed(view, g)
    v = survey_lines(row, "valley")
    crests = np.concatenate([survey_lines(row, k) for k in ("ridge", "hip", "terrace-step")])
    rng = np.random.default_rng(int.from_bytes(data.key(uid)[:8], "little"))
    bx, bf = bays.observe(photo, roof, g)
    by = reference_pairs(bx, v).any(1)
    negatives = crests[rng.choice(len(crests), min(12, len(crests)), replace=False)]
    candidates = [v, negatives]
    for delta in (0.11, 0.26, 0.65, 1.05):
        # Real terrace steps and convex crests teach the opposite cross-section.
        # Independent displacement of the interior end teaches the correct junction.
        for truth in (v, negatives):
            if not len(truth):
                continue
            u = geom.units(truth[:, 1] - truth[:, 0])
            n = u[:, ::-1] * [-1, 1]
            candidates.append(
                truth
                + n[:, None] * rng.normal(0, delta, (len(truth), 2, 1))
                + u[:, None] * rng.normal(0, delta * 0.8, (len(truth), 2, 1))
            )
    p = np.concatenate(candidates)
    feet, gap = model.nearest_rim(p.reshape(-1, 2), rim)
    gap = gap.reshape(-1, 2)
    p = np.where((gap < 0.46)[:, :, None], feet.reshape(-1, 2, 2), p)[gap.min(1) < 0.46]
    if len(p):
        p = p[np.linalg.norm(p[:, 1] - p[:, 0], axis=1) > 1.35]
    x, _ = model.features(view, g, shape, rim, edges, nodes, p)
    matches = reference_pairs(p, v)
    gap = endpoint_gaps(p, v)
    precise = (
        np.where(matches, np.exp(-0.5 * (gap / 0.75) ** 2), 0).max(1)
        if len(v)
        else np.zeros(len(p))
    )
    y = np.column_stack([matches.any(1), precise])
    file = data.WORK / "appearance" / (uid + ".npz")
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, x=x, y=y, bf=bf, by=by)


def train():
    group = split_rosters()["train"]
    with ProcessPoolExecutor(8, initializer=initialise_runtime) as pool:
        list(pool.map(augmented, group))
    feats = []
    targets = []
    weights = []
    bay = []
    labels = []
    weight_b = []
    for r in group:
        uid = r["id"]
        with np.load(data.WORK / "appearance" / (uid + ".npz")) as d:
            if len(d["x"]):
                feats.append(d["x"])
                targets.append(d["y"])
                weights.append(np.where(d["y"][:, 0] > 0, 1.7, 0.85))
            if len(d["bf"]):
                y = d["by"].astype(float)
                bay.append(d["bf"][:, :-1])
                labels.append(y)
                weight_b.append(np.where(y > 0, min(16.0, 32 / max(1, y.sum())), 1.0))
        with np.load(data.WORK / "bank/train" / (uid + ".npz")) as d:
            x, y = d["x"], d["y"]
            if not len(x):
                continue
            yes = y[:, 0] > 0
            no = np.flatnonzero(~yes)
            rng = np.random.default_rng(int.from_bytes(data.key(uid)[:8], "little"))
            ix = np.r_[np.flatnonzero(yes), rng.choice(no, min(len(no), 150), replace=False)]
            feats.append(x[ix])
            targets.append(y[ix])
            weights.append(np.where(yes[ix], min(12.0, 36 / max(1, yes.sum())), 1.0))

    def fit(x, y, w, file):
        forest = ExtraTreesRegressor(
            n_estimators=112,
            min_samples_leaf=3,
            max_depth=26,
            max_features=0.68,
            bootstrap=True,
            max_samples=0.9,
            random_state=36041,
            n_jobs=6,
        )
        X = np.concatenate(x)
        Y = np.concatenate(y)
        forest.fit(X, Y, sample_weight=np.concatenate(w))
        head = arrays(forest)
        np.savez_compressed(file, **head)
        from ..roof_shape_model import estimates

        np.testing.assert_allclose(estimates(X[::91], head), forest.predict(X[::91]), atol=1e-6)
        print(file, len(X), int(Y[:, 0].sum()), flush=True)
        return len(X), int(Y[:, 0].sum())

    n, m = fit(feats, targets, weights, data.WORK / "forest.npz")
    bn, bm = fit(
        bay, [a[:, None].repeat(2, axis=1) for a in labels], weight_b, data.WORK / "bay.npz"
    )
    write(
        data.WORK / "fit.json",
        dict(
            trainingRoofs=len(group),
            trainingTiles=sorted({r["spatialGroup"] for r in group}),
            trainingCandidates=n,
            positiveCandidates=m,
            parallelBayCandidates=bn,
            positiveBayCandidates=bm,
            weights=digest(data.WORK / "forest.npz"),
            bayWeights=digest(data.WORK / "bay.npz"),
        ),
    )


if __name__ == "__main__":
    initialise_runtime()
    train()

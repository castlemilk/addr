"""Fit explicit crest evidence and the relative position of the drain between facing slopes."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from PIL import Image
from shapely.affinity import scale
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from sklearn.ensemble import ExtraTreesRegressor

from .. import adjacent_crest_valleys as pairs
from .. import first_valley_junctions as model
from .. import intersecting_pitch_evidence as geom
from .. import wing_valley_spans as wings
from ..roof_terrace_evidence import RoofImage
from . import first_valley_sources as data
from .fit_roof_shapes import arrays
from .terrace_rim_learning import reference_pairs
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write


def extract(r):
    uid = r["id"]
    g = r["metresPerPixel"]
    p = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    shape = orient(scale(p, xfact=g, yfact=g, origin=(0, 0)), sign=1)
    ridges = survey_lines(r, "ridge")
    valleys = survey_lines(r, "valley")

    def wide(span):
        return (
            np.linalg.norm(span[1] - span[0]) >= 5
            and max(shape.boundary.distance(Point(t)) for t in span) < 0.75
        )

    crests = [q for q in ridges if wide(q)]
    drains = [q for q in valleys if wide(q)]
    fractions = []
    for a, b in combinations(crests, 2):
        pair = pairs.query_pair(a, b)
        if pair is None:
            continue
        a, b, _ = pair
        vec = b.mean(0) - a.mean(0)

        start = a.mean(0)

        def frac(t, origin=start, direction=vec):
            return (t.mean(0) - origin) @ direction / (direction @ direction)

        if any(
            0.12 < frac(v) < 0.88 and pairs.offset(v, a * (1 - frac(v)) + b * frac(v)) < 1
            for v in crests
        ):
            continue
        for v in drains:
            u = frac(v)
            if 0.2 < u < 0.8 and pairs.offset(v, a * (1 - u) + b * u) < 0.8:
                fractions.append(u)
    with np.load(data.WORK / "bank/train" / (uid + ".npz")) as d:
        raw, features = d["p"], d["x"]
    if not len(raw):
        return None
    hit = reference_pairs(raw, ridges).any(1)
    through = features[:, 3] > 0.5
    hard = reference_pairs(raw, valleys).any(1)
    neg = np.flatnonzero(~hit & ~hard)
    rng = np.random.default_rng(int.from_bytes(data.key(uid)[:8], "little"))
    ix = np.r_[
        np.flatnonzero(hit | hard),
        rng.choice(neg, min(48, len(neg)), replace=False),
        np.flatnonzero(through),
    ]
    ix = np.unique(ix)
    X = [features[ix]]
    Y = [hit[ix]]
    W = [np.where(hit[ix], min(8, 32 / max(1, hit[ix].sum())), 1)]
    labelled = np.concatenate([ridges, valleys, survey_lines(r, "hip")])
    if len(labelled):
        view = RoofImage(Image.open(r["image"]["path"]), p, g)
        rim = np.concatenate(
            [
                np.stack([ring.coords[:-1], ring.coords[1:]], axis=1)
                for ring in (shape.exterior, *shape.interiors)
            ]
        )
        vectors = geom.units(labelled[:, 1] - labelled[:, 0])[:, ::-1] * [-1, 1]
        segments = np.concatenate(
            [labelled, labelled + 0.16 * vectors[:, None], labelled - 0.16 * vectors[:, None]]
        )
        feet, gap = model.nearest_rim(segments.reshape(-1, 2), rim)
        gap = gap.reshape(-1, 2)
        segments = np.where((gap < 0.5)[:, :, None], feet.reshape(-1, 2, 2), segments)[
            gap.min(1) < 0.5
        ]
        if len(segments):
            edges = wings.image_edges(view, g)
            _, nodes = geom.observed(view, g)
            added, _ = model.features(view, g, shape, rim, edges, nodes, segments)
            truth = reference_pairs(segments, ridges).any(1)
            X.append(added)
            Y.append(truth)
            W.append(np.where(truth, 2, 1))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(W), fractions


def run():
    rows = data.population("train")
    with ProcessPoolExecutor(7, initializer=initialise_runtime) as pool:
        banks = [v for v in pool.map(extract, rows) if v is not None]
    X = np.concatenate([v[0] for v in banks])
    Y = np.concatenate([v[1] for v in banks]).astype(float)
    fit = ExtraTreesRegressor(
        n_estimators=96,
        min_samples_leaf=4,
        max_depth=22,
        max_features=0.68,
        bootstrap=True,
        random_state=36127,
        n_jobs=6,
    )
    fit.fit(X, np.column_stack([Y, Y]), sample_weight=np.concatenate([v[2] for v in banks]))
    file = data.WORK / "crests.npz"
    np.savez_compressed(file, **arrays(fit))
    fractions = np.array([u for v in banks for u in v[3]])
    centre = np.median(fractions)
    report = read(data.WORK / "fit.json")
    report.update(
        crestWeights=digest(file),
        crestTrainingExamples=len(X),
        crestPositiveExamples=int(Y.sum()),
        crestPair=dict(
            fraction=float(centre),
            toleranceFraction=float(
                np.clip(np.quantile(abs(fractions - centre), 0.90) + 0.04, 0.075, 0.21)
            ),
            measuredTriples=len(fractions),
            trainingRoofs=sum(bool(v[3]) for v in banks),
        ),
    )
    write(data.WORK / "fit.json", report)
    print(report["crestPair"], flush=True)


if __name__ == "__main__":
    initialise_runtime()
    run()

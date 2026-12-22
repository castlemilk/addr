"""Train valley, terrace-step and endpoint targets from separate surveyed roof tiles."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import aerial_valley_roles as model
from ..roof_shape_model import estimates
from .small_eave_returns import digest, write
from .swiss_valley_labels import roof_heights

WORK = Path(".run/aerial-valley-roles")


def short_survey_lines(row):
    """Recover short, unfragmented contacts omitted by the catalogue's 1.70 m export floor."""
    tri = np.asarray(row["survey"]["triangles"])
    edges = np.concatenate([tri[:, [i, (i + 1) % 3], :2] for i in range(3)])
    flip = (edges[:, 0, 0] > edges[:, 1, 0]) | (
        (edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] > edges[:, 1, 1])
    )
    edges[flip] = edges[flip, ::-1]
    edges = np.unique(edges, axis=0)
    d = edges[:, 1] - edges[:, 0]
    size, axes = np.linalg.norm(d, axis=1), model.evidence.units(d)
    ids = np.flatnonzero((size >= 0.70) & (size < 1.70))
    paths, roles = [], []
    if len(ids):
        near = np.linalg.norm(edges[ids, None, :, None] - edges[None, :, None], axis=4).min((2, 3))
        aligned = (near < 0.05) & (abs(axes[ids] @ axes.T) > 0.99) & (size > 0.2)
        aligned[np.arange(len(ids)), ids] = False
        ids = ids[~aligned.any(1)]
    if len(ids):
        axis = axes[ids]
        normal = axis[:, ::-1] * [-1, 1]
        centre = edges[ids, :1] + np.linspace(0.14, 0.86, 9)[None, :, None] * d[ids, None]
        offsets = np.array([-0.36, -0.16, 0.16, 0.36])
        xy = centre[:, :, None] + normal[:, None, None] * offsets[None, None, :, None]
        z, grade = roof_heights(xy, tri)
        slope = (grade * normal[:, None, None]).sum(3)
        valid = np.isfinite(z).all(2)
        at_edge = np.where(np.isfinite(z), z, 0) - slope * offsets
        # Both samples on each flank must project back to the same plane at the seam.
        valid &= (abs(at_edge[:, :, 0] - at_edge[:, :, 1]) < 0.08) & (
            abs(at_edge[:, :, 2] - at_edge[:, :, 3]) < 0.08
        )
        jump = at_edge[:, :, 2:].mean(2) - at_edge[:, :, :2].mean(2)
        trough = (
            (abs(jump) < 0.10) & (slope[:, :, :2].max(2) < -0.10) & (slope[:, :, 2:].min(2) > 0.10)
        )
        step = np.maximum(((jump > 0.42) & valid).sum(1), ((jump < -0.42) & valid).sum(1)) >= 7
        valley = (trough & valid).sum(1) >= 7
        for slot, mask in enumerate((valley, step)):
            paths.extend(edges[ids[mask]])
            roles.extend([slot] * int(mask.sum()))
    g = row["metresPerPixel"]
    points = (
        np.asarray(paths).reshape(-1, 2, 2) * [1, -1] + np.asarray(row["survey"]["pixelOrigin"]) * g
    )
    return points, np.array(roles, dtype=int)


def targets(paths, valleys, steps):
    from .terrace_rim_learning import reference_pairs

    matched = reference_pairs(paths, valleys)
    valley = matched.any(1)
    step = reference_pairs(paths, steps).any(1)
    precise = np.zeros(len(paths))
    if len(valleys):
        direct = np.linalg.norm(paths[:, None] - valleys, axis=3).max(2)
        reversed_ = np.linalg.norm(paths[:, None] - valleys[:, ::-1], axis=3).max(2)
        gap = np.minimum(direct, reversed_)
        precise = np.where(matched, np.exp(-0.5 * (gap / 0.5) ** 2), 0).max(1)
    return np.column_stack((valley, step, precise))


def extract(row):
    from .terrace_rim_learning import photographed

    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    scene = model.context(roof, g, views)
    seed = int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)

    def take(indices, cap):
        return rng.choice(indices, min(len(indices), cap), replace=False)

    def lines(kinds):
        return (
            np.asarray(
                [
                    q["points"]
                    for q in row["internalLines"]
                    if q["kind"] in kinds and len(q["points"]) == 2
                ],
                float,
            ).reshape(-1, 2, 2)
            * g
        )

    short, roles = short_survey_lines(row)
    valleys = np.concatenate((lines(("valley",)), short[roles == 0]))
    steps = np.concatenate((lines(("terrace-step",)), short[roles == 1]))
    pairs, rims = model.photographed_pairs(scene, views, [], g)
    native = []
    for natural in (pairs, rims):
        y = targets(natural, valleys, steps)
        # Sample wrong handles on the same roof. Keep positive proposals from both generators.
        take_ix = np.r_[
            take(np.flatnonzero(y[:, 0]), 48),
            take(np.flatnonzero(y[:, 1]), 35),
            take(np.flatnonzero(~(y[:, :2] > 0).any(1)), 42),
        ]
        native.append(natural[take_ix])
    native = np.concatenate(native)
    folds = lines(("hip", "ridge"))
    exact = np.concatenate(
        (valleys, steps[take(np.arange(len(steps)), 16)], folds[take(np.arange(len(folds)), 10)])
    )
    paths = [native, exact]
    for refs, count in ((valleys, 16), (exact[len(valleys) :], 2)):
        if not len(refs):
            continue
        axis = model.evidence.units(refs[:, 1] - refs[:, 0])
        normal = axis[:, ::-1] * [-1, 1]
        # Small registration errors, early stops, and the next fork along the same crease.
        across = rng.normal(0, 0.16, (count, len(refs), 2, 1))
        along = rng.normal(0, 0.64, across.shape)
        along[::2, :, 0] *= 0.15
        paths.append((refs + across * normal[:, None] + along * axis[:, None]).reshape(-1, 2, 2))
    paths = np.concatenate(paths)
    size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    lengths_ok = (size >= 0.55) & (size <= 20)
    generated = (np.arange(len(paths)) < len(native))[lengths_ok]
    paths = paths[lengths_ok]
    if not len(paths):
        return None
    x = model.features(scene, paths, views, g)
    y = targets(paths, valleys, steps)
    # Where survey roles coincide under the metric tolerance the label is ambiguous.
    keep = y[:, :2].sum(1) < 2
    return x[keep], y[keep], np.bincount(roles, minlength=2), generated[keep]


def train():
    from sklearn.ensemble import ExtraTreesRegressor

    from .fit_roof_shapes import arrays
    from .train_intersecting_pitches import CORPUS, splits

    groups = splits()
    roster = groups["train"]
    manifest = {k: digest(CORPUS / (k + ".jsonl")) for k in groups}
    with ProcessPoolExecutor(6) as pool:
        examples = []
        for i, example in enumerate(pool.map(extract, roster, chunksize=4), 1):
            if example is not None and len(example[0]):
                examples.append(example)
            if i % 400 == 0:
                print("Training roofs processed", i, flush=True)
    x = np.concatenate([q[0] for q in examples])
    y = np.concatenate([q[1] for q in examples])
    weight = np.concatenate([np.full(len(b), 1 / np.sqrt(len(b))) for _, b, _, _ in examples])
    weight *= np.where(y[:, 0] > 0, 3.0, 1.0)
    fit = ExtraTreesRegressor(
        n_estimators=64,
        max_depth=17,
        min_samples_leaf=5,
        max_features=0.68,
        random_state=8297,
        n_jobs=6,
    )
    fit.fit(x, y, sample_weight=weight)
    packed = arrays(fit)
    np.testing.assert_allclose(estimates(x[:256], packed), fit.predict(x[:256]), atol=1e-7)
    native = np.concatenate([q[3] for q in examples])
    fit.fit(x[native], y[native], sample_weight=weight[native])
    location = arrays(fit)
    np.testing.assert_allclose(
        estimates(x[native][:256], location), fit.predict(x[native][:256]), atol=1e-7
    )
    packed.update({"location_" + k: v for k, v in location.items()})
    WORK.mkdir(parents=True, exist_ok=True)
    weight_path = WORK / "trained.npz"
    np.savez_compressed(weight_path, **packed)
    card = dict(
        version=model.VERSION,
        weights=digest(weight_path),
        rosters=manifest,
        trainingRoofs=len(examples),
        trainingTiles=len({r["spatialGroup"] for r in roster}),
        examples=len(y),
        valleyExamples=int(y[:, 0].sum()),
        stepExamples=int(y[:, 1].sum()),
        locatedExamples=int(native.sum()),
        locatedValleys=int(y[native, 0].sum()),
        locatedSteps=int(y[native, 1].sum()),
        surveyedValleys=sum(q["kind"] == "valley" for r in roster for q in r["internalLines"]),
        surveyedSteps=sum(q["kind"] == "terrace-step" for r in roster for q in r["internalLines"]),
        additionalShortValleys=int(sum(q[2][0] for q in examples)),
        additionalShortSteps=int(sum(q[2][1] for q in examples)),
        heads=["valley match", "terrace-step match", "valley endpoint agreement"],
    )
    write(WORK / "training.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    train()

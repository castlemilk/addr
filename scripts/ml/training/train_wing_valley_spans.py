"""Fit wing-valley and endpoint scores from disjoint roof surveys and native aerials."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import wing_valley_spans as model
from .small_eave_returns import digest, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_aerial_valley_roles import short_survey_lines
from .train_intersecting_pitches import CORPUS, splits

WORK = Path(".run/wing-valley-spans")


def survey_lines(row, kind):
    return (
        np.array(
            [q["points"] for q in row["internalLines"] if q["kind"] == kind], dtype=float
        ).reshape(-1, 2, 2)
        * row["metresPerPixel"]
    )


def endpoint_gaps(paths, refs):
    return np.minimum(
        np.linalg.norm(paths[:, None] - refs, axis=3).max(2),
        np.linalg.norm(paths[:, None] - refs[:, ::-1], axis=3).max(2),
    )


def targets(paths, valleys, steps, paired):
    match = reference_pairs(paths, valleys)
    precise = np.zeros(len(paths))
    if len(valleys):
        gap = endpoint_gaps(paths, valleys)
        precise = np.where(match, np.exp(-0.5 * (gap / 0.50) ** 2), 0).max(1)
    step = reference_pairs(paths, steps).any(1)
    wing = match[:, paired].any(1)
    return np.column_stack([match.any(1), precise, step, wing])


def extract(row):
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    scene = model.scene_geometry(roof, g, views)
    paths = model.candidates(scene)
    catalogue = survey_lines(row, "valley")
    short, roles = short_survey_lines(row)
    valleys = np.concatenate([catalogue, short[roles == 0]])
    steps = np.concatenate([survey_lines(row, "terrace-step"), short[roles == 1]])
    near = np.linalg.norm(valleys[:, None, :, None] - valleys[None, :, None], axis=4).min((2, 3))
    np.fill_diagonal(near, np.inf)
    paired = (near <= 0.35).any(1)
    y = targets(paths, valleys, steps, paired)
    gap = endpoint_gaps(paths, catalogue)
    covered = (gap <= 0.5).any(0).sum()
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8], "little")
    )

    def take(mask, n):
        ix = np.flatnonzero(mask)
        return rng.choice(ix, min(len(ix), n), replace=False)

    positive = y[:, 0] > 0
    negative = ~positive & (y[:, 2] == 0)
    near_wrong = ((gap < 2.2).any(1) & negative) if len(catalogue) else np.zeros(len(paths), bool)
    use = np.unique(
        np.r_[
            take(positive, 130),
            take(y[:, 2] > 0, 45),
            take(near_wrong, 65),
            take(negative, 105 if len(valleys) else 35),
        ]
    )
    native = paths[use]
    # Matched real outlines with the wrong length teach when the visual crease actually stops.
    extras = [valleys, steps[take(np.ones(len(steps), bool), 9)]]
    for kind in ("hip", "ridge"):
        lines = survey_lines(row, kind)
        extras.append(lines[take(np.ones(len(lines), bool), 7)])
    if len(valleys):
        unit = model.units(valleys[:, 1] - valleys[:, 0])
        normal = unit[:, ::-1] * [-1, 1]
        shift = rng.normal(0, 0.14, (7, len(valleys), 2, 1)) * normal[:, None]
        slide = rng.normal(0, 0.46, (7, len(valleys), 2, 1)) * unit[:, None]
        extras.append((valleys + shift + slide).reshape(-1, 2, 2))
    p = np.concatenate([native, *extras])
    valid = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) >= 0.72
    if not valid.any():
        return None
    is_native = (np.arange(len(p)) < len(native))[valid]
    p = p[valid]
    y = targets(p, valleys, steps, paired)
    keep = (y[:, 0] + y[:, 2]) < 2
    if not keep.any():
        return None
    x = model.features(scene, views, p[keep], g)
    return x, y[keep], is_native[keep], [len(catalogue), covered, len(valleys), paired.sum()]


def train():
    from sklearn.ensemble import ExtraTreesRegressor

    from .fit_roof_shapes import arrays

    groups = splits()
    with ProcessPoolExecutor(6) as pool:
        data = []
        for i, output in enumerate(pool.map(extract, groups["train"], chunksize=3), 1):
            if output is not None:
                data.append(output)
            if i % 400 == 0:
                print("Training roofs processed", i, flush=True)
    x = np.concatenate([a[0] for a in data])
    y = np.concatenate([a[1] for a in data])
    native = np.concatenate([a[2] for a in data])
    counts = np.sum([a[3] for a in data], axis=0)
    weight = np.concatenate([np.full(len(a[0]), 1 / np.sqrt(len(a[0]))) for a in data])
    weight *= np.where(y[:, 0] > 0, 4.0, 1.0) * np.where(native, 1.0, 0.48)
    forest = ExtraTreesRegressor(
        n_estimators=80,
        max_depth=18,
        min_samples_leaf=4,
        max_features=0.58,
        random_state=49031,
        n_jobs=6,
    )
    forest.fit(x, y, sample_weight=weight)
    packed = arrays(forest)
    np.testing.assert_allclose(model.estimates(x[:128], packed), forest.predict(x[:128]), atol=1e-7)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / "trained.npz", **packed)
    card = dict(
        version=model.VERSION,
        weights=digest(WORK / "trained.npz"),
        rosters={p: digest(CORPUS / (p + ".jsonl")) for p in groups},
        trainingRoofs=len(data),
        trainingTiles=len({r["spatialGroup"] for r in groups["train"]}),
        examples=len(x),
        natural=int(native.sum()),
        naturalValleys=int(y[native, 0].sum()),
        surveyedValleys=int(counts[0]),
        locatedEnds=int(counts[1]),
        withShort=int(counts[2]),
        pairedValleys=int(counts[3]),
        features=x.shape[1],
        heads=["valley match", "both endpoints", "raised step", "shared valley head"],
    )
    write(WORK / "training.json", card)
    print({k: v for k, v in card.items() if k != "rosters"}, flush=True)


if __name__ == "__main__":
    train()

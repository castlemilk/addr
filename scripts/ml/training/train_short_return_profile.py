"""Learn which short lines follow a visible crease, using separate photographed stepped roofs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .. import roof_junction_returns as model
from .check_intersecting_pitches import stepped
from .small_eave_returns import digest, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import CORPUS, splits


def examples(row):
    cv2.setNumThreads(1)
    g = row["metresPerPixel"]
    surveyed = np.array([q["points"] for q in row["internalLines"] if len(q["points"]) == 2])
    if not len(surveyed) or not stepped(row):
        return None
    length = np.linalg.norm(surveyed[:, 1] - surveyed[:, 0], axis=1) * g
    short = surveyed[(0.75 <= length) & (length <= 3.5)]
    if not len(short):
        return None
    _, _, _, _, views = photographed(row)
    view = views[0]
    native = (short - view.origin) * view.scale
    normal = model.units(native[:, 1] - native[:, 0])[:, ::-1] * [-1, 1]
    # Matched negatives have the same heading, length, material and capture as their positive.
    # Exclude offsets that land on another surveyed fold or extend through the eave.
    offsets = np.stack([native + s * 0.75 / view.g * normal[:, None] for s in (-1, 1)])
    flat = offsets.reshape(-1, 2, 2)
    near_fold = reference_pairs((flat / view.scale + view.origin) * g, surveyed * g).any(axis=1)

    def inside(paths):
        return (view.sample(view.distance, paths, [0], 11)[:, :, 0] >= 0.45).mean(axis=1) >= 0.75

    valid = (inside(flat) & ~near_fold).reshape(2, -1) & inside(native)
    if not valid.any():
        return None
    pos = native[valid.any(axis=0)]
    neg = offsets[valid]
    x = model.seam_features(view, np.vstack((pos, neg)))
    return x, np.r_[np.ones(len(pos), dtype=bool), np.zeros(len(neg), dtype=bool)]


def main():
    groups = splits()
    data = {}
    for split in ("train", "calibration"):
        with ProcessPoolExecutor(5) as pool:
            examples_by_roof = [q for q in pool.map(examples, groups[split], chunksize=4) if q]
        xs, ys = zip(*examples_by_roof, strict=True)
        data[split] = np.vstack(xs), np.concatenate(ys), len(xs)
    x, y, _ = data["train"]
    scaler = StandardScaler().fit(x)
    fit = LogisticRegression(C=0.5, class_weight="balanced", random_state=67).fit(
        scaler.transform(x), y
    )
    card = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        weights=fit.coef_[0].tolist(),
        bias=float(fit.intercept_[0]),
        cohorts={},
    )
    for split, (x, y, roofs) in data.items():
        score = model.seam_scores(x, card)
        np.testing.assert_allclose(
            score, fit.decision_function(scaler.transform(x)), rtol=1e-9, atol=1e-9
        )
        ok = score >= 0
        card["cohorts"][split] = dict(
            roofs=roofs,
            rosterSha256=digest(CORPUS / (split + ".jsonl")),
            creases=int(y.sum()),
            creasesPassing=int((y & ok).sum()),
            offsets=int((~y).sum()),
            offsetsPassing=int((~y & ok).sum()),
        )
    write(model.PROFILE, card)
    print(card["cohorts"], flush=True)


if __name__ == "__main__":
    main()

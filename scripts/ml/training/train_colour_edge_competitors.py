"""Learn evidence for a raised step or a crest using separately surveyed colour edges."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import colour_edge_junctions as model
from .. import wing_valley_spans as wings
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_colour_edge_junctions import WORK, targets
from .train_intersecting_pitches import splits
from .train_wing_junction_choice import variants
from .train_wing_valley_spans import survey_lines


def sample(row):
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[-8:], "little")
    )
    classes = [
        survey_lines(row, "valley"),
        np.concatenate([survey_lines(row, "hip"), survey_lines(row, "ridge")]),
        survey_lines(row, "terrace-step"),
    ]
    ctx = model.Evidence(roof, g, views)
    seeds = np.concatenate([q[rng.permutation(len(q))[:15]] for q in classes])
    raw = np.concatenate([wings.image_edges(v, g) for v in views])
    p = np.concatenate([seeds, variants(seeds, rng, 9), raw[rng.permutation(len(raw))[:38]]])
    length = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    p = p[(length > 0.72) & (length < 24)]
    p = p[wings.unique(p, 0.10)]
    if not len(p):
        return None
    y = np.column_stack([targets(p, r)[:, 5] for r in classes])
    hit = np.column_stack([reference_pairs(p, r).any(1) for r in classes])
    y = 0.55 * y + 0.45 * hit
    y = np.column_stack([y, 1 - y.max(1)])
    return ctx.describe(p), y


def main():
    rows = splits()["train"]
    with ProcessPoolExecutor(7) as pool:
        cases = [v for v in pool.map(sample, rows, chunksize=3) if v]
    x, y = (np.concatenate(items) for items in zip(*cases, strict=True))
    w = np.where(y[:, 0] > 0.55, 3, 1)
    reg = ExtraTreesRegressor(
        n_estimators=80,
        max_depth=15,
        min_samples_leaf=7,
        max_features=0.8,
        n_jobs=7,
        random_state=27566,
    )
    reg.fit(x, y, sample_weight=w)
    path = model.MODEL.with_name(model.VERSION + "-competing-fold.npz")
    np.savez_compressed(path, **arrays(reg))
    write(
        WORK / "competing.json",
        dict(
            weights=digest(path),
            roofs=len(cases),
            examples=len(x),
            labels=["valley", "ridge or hip", "raised step", "unsupported"],
        ),
    )
    print(len(cases), len(x), flush=True)


if __name__ == "__main__":
    main()

"""Fit a single-plane material classifier and extract eave evidence on separate regions."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_flat_square as model
from ..roof_local_terraces import predict_head
from . import flat_square_trial as trial
from .aerial_terrace_trial import inputs
from .fit_local_terraces import exported
from .flat_square_layouts import surveyed


def build(job):
    _, folder, row = job
    cv2.setNumThreads(1)
    _, _, roof, g, views = inputs(job)
    if all(view.features() is None for view in views):
        return None
    mat = model.material([model.photo_patch(view) for view in views])
    border = np.stack([model.outside_continuity(view) for view in views])
    _, _, one, _ = surveyed(row, folder)
    return row["id"], mat, np.r_[border.mean(0), np.ptp(border, axis=0)], one, row["tile"]


def run():
    weights = {}
    for part in (trial.TRAIN, trial.CALIBRATE):
        with ProcessPoolExecutor(6) as pool:
            rows = [v for v in pool.map(build, trial.learning(part), chunksize=6) if v is not None]
        ids, material, perimeter, one, tiles = map(np.asarray, zip(*rows, strict=True))
        if part == trial.TRAIN:
            keep = ~np.isin(tiles, list(trial.DEV_TILES))
            tree = HistGradientBoostingClassifier(
                max_iter=150,
                max_leaf_nodes=16,
                min_samples_leaf=18,
                l2_regularization=3,
                learning_rate=0.075,
                random_state=1313,
                early_stopping=False,
            ).fit(material[keep], one[keep], sample_weight=np.where(one[keep], 1.7, 1))
            weights = exported(tree, "material")
            np.savez_compressed(trial.WORK / "material.npz", **weights)
        prob = predict_head(material, weights, "material")
        np.savez_compressed(
            trial.WORK / (part + "-material.npz"), ids=ids, x=material, prob=prob[:, None]
        )
        np.savez_compressed(trial.WORK / (part + "-edges.npz"), ids=ids, x=perimeter)
        print(part, len(rows), flush=True)


if __name__ == "__main__":
    import os

    run()
    os._exit(0)

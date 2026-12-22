"""Score competing roof sections and the option to keep the footprint unchanged."""

import numpy as np
from scipy.special import expit


def inputs(x):
    # Contrast and colour on the exterior relative to the existing seam,
    # plus both returns. Do not use image margins or candidate counts.
    bands = x[:, 25:153].reshape(-1, 4, 32)
    far, join, weak, strong = bands.transpose(1, 0, 2)
    return np.column_stack((x, far - join, weak - join, strong - weak)).astype("f4")


def predict(x, model):
    if not len(x):
        return np.empty((0, 2))
    v = np.clip((inputs(x) - model["mean"]) * model["scale"], -5, 5)
    for j in range(3):
        v = v @ model["w" + str(j)] + model["b" + str(j)]
        if j < 2:
            v = v * expit(v)
    return v


def score(x, models):
    z = np.mean([predict(x, model) for model in models], axis=0)
    return expit((z[:, 0] + z[:, 1]) * 0.5)

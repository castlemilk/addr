"""Predict laser-like evidence on plain RGB patches, without range data at inference."""

from pathlib import Path

import numpy as np
import torch

from .student_photo_inputs import HEAD, TEST, network
from .student_roof_data import DEST, WORK, digest, read, write


def model(device):
    info = read(DEST / "laser.json")
    f = DEST / "laser.npz"
    if digest(f) != info["model"] or info["network"] != digest(Path(network.__file__)):
        raise ValueError("Changed checkpoint")
    return network.restore(f, device)


def cache(g, net):
    src = WORK / (g + "-photo.npz")
    x = np.load(src)["patches"]
    codes = np.vstack([network.predict(net, b) for b in np.array_split(x, len(x) // 192 + 1)])
    out = WORK / (g + "-laser.npy")
    np.save(out, codes)
    write(
        out.with_suffix(".json"),
        dict(model=digest(DEST / "laser.npz"), photos=digest(src), data=digest(out)),
    )
    print(g, codes.shape)


def signal(g):
    out = WORK / (g + "-laser.npy")
    meta = read(out.with_suffix(".json"))
    if (
        meta["model"] != digest(DEST / "laser.npz")
        or meta["data"] != digest(out)
        or meta["photos"] != digest(WORK / (g + "-photo.npz"))
    ):
        raise ValueError("Mismatched images or detector")
    return np.load(out)


if __name__ == "__main__":
    import time

    for _ in range(100):
        if (DEST / "laser.json").exists():
            break
        time.sleep(2)
    torch.set_num_threads(3)
    net = model("mps" if torch.backends.mps.is_available() else "cpu")
    for g in (*HEAD, "validation", *TEST):
        for _ in range(120):
            if (WORK / (g + "-features.json")).exists():
                break
            time.sleep(2)
        cache(g, net)

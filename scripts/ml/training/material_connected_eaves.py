"""Independent material and step alternatives. The view used for lookup carries no labels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from .. import roof_connected_material as material
from . import inputs_connected_eaves as first
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

META = OUT / "colour.json"


def observe(p, rgb, g):
    main, body, layer, score, meta = material.proposals(p, rgb, g)
    mat, axes, image, seed, prob, grad = meta
    contour = np.maximum(*grad)
    channels = np.dstack(
        [
            prob,
            contour,
            grad[0],
            grad[1],
            np.maximum(0.0, prob - seed),
            np.maximum(0.0, seed - prob),
        ]
    )

    def values(a):
        return np.r_[
            first.model.structural(a, g),
            first.model.evidence(a, p, (p, mat, axes), channels, seed, g),
        ]

    common = np.r_[axes[2:], score, values(p)]
    choices = []

    def add(name, q):
        if p.equals(q) or not first.model.fit.ok(p, q) or any(b.equals(q) for _, b, _ in choices):
            return
        choices.append((name, q, np.r_[common, values(q)]))

    add("cover", body)
    add("material", main)
    add("return", first.model.useful_patch(p, body, g))
    return dict(choices=choices, rectangle=layer, confidence=score)


def collect(record):
    path = Path(record["photo"]["path"])
    if digest(path) != record["photo"]["sha256"]:
        raise ValueError(path)
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return observe(record["p"], rgb, record["g"])


def signature():
    return {str(f): digest(f) for f in [Path(__file__), Path(material.__file__), first.META]}


def load_first(group):
    meta = read(first.META)[group]
    file = WORK / (group + ".joblib")
    if first.signature() != meta["source"] or digest(file) != meta["sha"]:
        raise ValueError("Changed alternatives")
    return joblib.load(file)


def main():
    check()
    groups = {}
    with ProcessPoolExecutor(4, initializer=first.initialize) as pool:
        for group in ("local", "train", "calibration", "confirmation", "unseen"):
            file = WORK / ("material-" + group + ".joblib")
            stamp = file.with_suffix(".json")
            if stamp.exists():
                v = read(stamp)
                if v["sha"] != digest(file) or v["source"] != signature():
                    raise ValueError("Resumed material fit differs")
                groups[group] = v
                continue
            records = load_first(group)
            output = []
            for i, r in enumerate(pool.map(collect, records, chunksize=8)):
                if i % 600 == 0:
                    print(group, i)
                output.append(r)
            joblib.dump(output, file, compress=1)
            groups[group] = dict(source=signature(), sha=digest(file), count=len(output))
            save(stamp, groups[group])
    save(META, groups)


if __name__ == "__main__":
    main()

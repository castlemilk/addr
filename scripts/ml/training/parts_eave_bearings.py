"""Extra coverage for individually labelled roof levels with noisy tree-side corners."""

import hashlib
import pickle

import cv2
import numpy as np
from shapely import Polygon

from . import collect_eave_bearings as sample
from .reserve_eave_bearings import OUT, SPLIT, WORK, files, read, seal, verify

DATA = WORK / "levels.pkl"
LOG = OUT / "parts.json"


def interrupted(y, g, key):
    """Follow one incoming eave to a clipped, noisy return. Leave the opposite sides intact."""
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    v, t, n, d = sample.geom.spans(y)
    for repeat in range(5):
        i = repeat % 4
        rest = np.roll(v, -i, axis=0)
        a, b, _, e = rest
        if repeat == 4:  # all four sides noisy, no missing wing
            points = []
            for start, direction, normal, length in zip(v, t, n, d, strict=True):
                for portion in [0.03, 0.27, 0.52, 0.8, 0.97]:
                    points.append(
                        start
                        + direction * portion * length
                        + normal * rng.uniform(-0.085, 0.085) / g
                    )
            p = Polygon(points)
        else:
            x = a + (e - a) * rng.uniform(0.34, 0.78)
            z = a + (b - a) * rng.uniform(0.25, 0.68)
            u = np.linspace(0, 1, 9)[:, None]
            segment = x + (z - x) * u
            segment[1:-1] += rng.normal(0, 0.068 / g, (7, 2))
            p = Polygon(np.vstack([segment, rest[1:]]))
        if p.is_valid and 0.63 < p.area / y.area < 1.2:
            yield ("noisy" if repeat == 4 else "leaves"), p


def main():
    verify()
    cv2.setNumThreads(1)
    label = sample.first.src.data.LABEL
    split = read(SPLIT)["roles"]
    folds = read(sample.first.META)["folds"]
    nets = [sample.first.load(i) for i in range(4)]
    parts = {"train": [], "calibration": []}
    manifest = []
    for r in read(label)["rows"]:
        role = r["role"]
        if role not in parts:
            continue
        assert role == split[r["id"]]
        net = nets[3 if role == "calibration" else folds[r["sha"]]]
        frame = sample.first.src.photo(r)
        g = r["g"]
        for j, shape in enumerate(r["parts"][1:], start=1):
            if len(shape) != 4:
                continue
            key = r["id"] + "-" + str(j)
            y = Polygon(shape)
            manifest.append([r["id"], j, role, r["sha"]])
            for mode, p in interrupted(y, g, key):
                # Only need the whole-frame options for this additional loss.
                v = sample.geom.spans(p)[0]
                if len(v) > 4:
                    row = sample.record(r, frame, p, y, mode, "level-" + str(j), net)
                    row["offers"] = [o for o in row["offers"] if o["kind"] == "frame"]
                    parts[role].append(row)
        if len(parts["train"]) % 20 == 0:
            print(r["id"])
    if not DATA.exists():
        DATA.write_bytes(pickle.dumps(parts, protocol=5))
    elif pickle.loads(DATA.read_bytes()) != parts:
        raise ValueError("Different training levels")
    counts = {k: [len(rows), sum(len(z["offers"]) for z in rows)] for k, rows in parts.items()}
    seal(
        LOG,
        dict(
            counts=counts,
            manifest=manifest,
            files=files(DATA, label, __file__, sample.__file__, sample.geom.__file__, SPLIT),
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()

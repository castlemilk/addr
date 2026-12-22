"""Generate paired examples on development images only, cross-fitted by photo."""

import hashlib
import pickle
from collections import Counter

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import rotate

from .. import eave_bearings as geom
from . import samples_eave_pivots as errors
from . import train_eave_pivots as first
from .reserve_eave_bearings import OUT, SPLIT, WORK, files, parent, read, seal, verify
from .samples_run_offsets import scores

DATA = WORK / "train.pkl"
MANIFEST = OUT / "examples.json"


def perturb(y, g, seed):
    for mode, p in errors.damaged(y, g, seed):
        if mode in ("intact", "shift", "tilt", "pair", "step", "cut"):
            yield mode, p
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))
    # Displace one end of a span either side of a fixed interior pivot.
    v, t, n, d = geom.spans(y)
    for i in rng.permutation(len(v)):
        if d[i] * g < 3 or abs(t[i - 1] @ t[i]) > 0.29 or abs(t[(i + 1) % len(t)] @ t[i]) > 0.29:
            continue
        r = rng.uniform(0, 1)
        z = rng.choice([-1, 1]) * rng.uniform(0.75, 1.63) / g
        q = v.copy()
        j = (i + 1) % len(v)
        q[i] += t[i - 1] * z * r / (t[i - 1] @ n[i])
        q[j] -= t[j] * z * (1 - r) / (t[j] @ n[i])
        p = Polygon(q, y.interiors)
        if p.is_valid and p.hausdorff_distance(y) * g > 0.4:
            yield "swivel", p
            break
    # A global change in camera direction alone is not evidence of a structural error.
    yield "camera", rotate(y, rng.choice([-1, 1]) * rng.uniform(2.1, 7.6))


def record(r, frame, p, y, mode, scope, net):
    g = r["g"]
    _, opts = geom.candidates(p, frame, g, net)
    return dict(
        key=r["id"],
        scope=scope,
        mode=mode,
        base=scores(p, p, y, g),
        offers=[dict(kind=kind, x=x, y=scores(p, q, y, g)) for kind, q, x in opts],
    )


def batch(records, net, actual):
    for r in records:
        frame = first.src.photo(r)
        for scope, y in first.src.examples(r):
            for mode, p in perturb(y, r["g"], r["id"] + scope + "bearings1"):
                yield record(r, frame, p, y, mode, scope, net)
        for a in actual:
            if a["id"] == r["id"]:
                yield record(
                    r, frame, Polygon(*a["start"]), Polygon(*a["truth"]), "native", a["mode"], net
                )


def main():
    verify()
    cv2.setNumThreads(1)
    roles = read(SPLIT)["roles"]
    folds = read(first.META)["folds"]
    train = first.src.sources("train")
    cal = first.src.sources("calibration")
    actual = [
        v
        for v in read(parent.base.CACHE / "actual.json")["rows"]
        if roles[v["id"]] in ("train", "calibration")
    ]
    parts = {"train": [], "calibration": []}
    for j in range(4):
        selected = cal if j == 3 else [r for r in train if folds[r["sha"]] == j]
        role = "calibration" if j == 3 else "train"
        assert all(roles[r["id"]] == role for r in selected)
        for z in batch(selected, first.load(j), actual):
            parts[role].append(z)
            if len(parts[role]) % 60 == 1:
                print(j, len(parts[role]), z["key"])
    if not DATA.exists():
        DATA.write_bytes(pickle.dumps(parts, protocol=5))
    elif pickle.loads(DATA.read_bytes()) != parts:
        raise ValueError("Training replay mismatch")
    counts = {
        k: dict(
            n=len(rows),
            roofs=len(set(r["key"] for r in rows)),
            options=sum(len(z["offers"]) for z in rows),
            modes=Counter(z["mode"] for z in rows),
        )
        for k, rows in parts.items()
    }
    seal(
        MANIFEST,
        dict(
            counts=counts,
            files=files(
                SPLIT,
                DATA,
                __file__,
                first.META,
                geom.__file__,
                errors.__file__,
                scores.__code__.co_filename,
            ),
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()

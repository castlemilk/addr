"""Learn an eave score on archived Vicmap traces. Calibration and evaluation windows are excluded."""

import pickle

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import run_offsets as lines
from . import data_level_contours as data
from .reserve_run_offsets import OUT, PRIOR, ROOT, SPLIT, digest, read, seal, verify

MODEL = ROOT / "colour.pkl"
META = OUT / "fit.json"


def photo(r):
    if digest(r["photo"]) != r["sha"]:
        raise ValueError("Different photo")
    with Image.open(r["photo"]) as image:
        return lines.image_data(np.asarray(image.convert("RGB")))


def examples(record):
    p = Polygon(*record["primary"])
    q = Polygon(*record["full"])
    yield "primary", p
    if (p ^ q).area * record["g"] ** 2 > 0.6:
        yield "full", q


def sources(role):
    assigned = read(PRIOR / "split.json")["rows"]
    records = data.development(role)
    if {k for k, r in assigned.items() if r["role"] == role} != {r["id"] for r in records}:
        raise ValueError("Rosters do not match")
    for r in records:
        if r["sha"] != assigned[r["id"]]["sha"]:
            raise ValueError(r["id"])
    return records


def sample(records):
    rng = np.random.default_rng(22538)
    xx, yy, ww = [], [], []
    examples_used = []
    for r in records:
        frame = photo(r)
        for label, p in examples(r):
            g = r["g"]
            a, t, n, d = lines.spans(p)
            take = d * g >= 1.35
            a, t, n, d = (q[take] for q in (a, t, n, d))
            if len(a) == 0:
                continue
            examples_used.append([r["id"], label, len(a)])
            # Tangential clipping at either end, posture jitter, and a subpixel centre.
            for repeat in range(3):
                end = rng.uniform(-0.75, 0.75, (len(a), 2)) / g if repeat else np.zeros((len(a), 2))
                end = np.clip(end, -d[:, None] * 0.25, d[:, None] * 0.25)
                off = rng.uniform(-0.5, 0.5, len(a)) * lines.STEP
                tilt = rng.normal(0, 0.013 if repeat else 0, len(a))
                direction = t * np.cos(tilt[:, None]) + n * np.sin(tilt[:, None])
                normal = direction[:, ::-1] * [1, -1]
                base = (
                    a
                    + t * (d * 0.5 + end[:, 0])[:, None]
                    - direction * d[:, None] * 0.5
                    + n * (off / g)[:, None]
                )
                x, _ = lines.strip(frame, base, direction, normal, d + end[:, 1] - end[:, 0], g)
                distance = lines.SEARCH[None, :] + off[:, None]
                y = np.exp(-0.5 * (distance / 0.205) ** 2)
                weight = np.sqrt(np.clip(d * g, 1, 12))[:, None] * (1 + 2 * y)
                xx.append(x.reshape(-1, x.shape[-1]))
                yy.append(y.ravel())
                ww.append(weight.ravel())
    return np.vstack(xx), np.hstack(yy), np.hstack(ww), examples_used


def main():
    verify()
    cv2.setNumThreads(1)
    x, y, w, used = sample(sources("train"))
    print("Training", x.shape, len(used), len(set(a[0] for a in used)))
    model = HistGradientBoostingRegressor(
        random_state=22091,
        learning_rate=0.085,
        max_iter=90,
        l2_regularization=4,
        min_samples_leaf=40,
        max_leaf_nodes=20,
        early_stopping=False,
    )
    model.fit(x, y, sample_weight=w)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(model, protocol=5))
    check = pickle.loads(MODEL.read_bytes())
    if not np.allclose(check.predict(x), model.predict(x), atol=1e-9):
        raise ValueError("Unreproducible")
    seal(
        META,
        dict(
            files={
                str(f): digest(f)
                for f in (SPLIT, MODEL, data.LABEL, data.OLD / "annotations.json", __file__)
            },
            bank=used,
            features=int(x.shape[1]),
            points=int(len(y)),
            step=lines.STEP,
        ),
    )
    print(digest(MODEL))


def load():
    for f, k in read(META)["files"].items():
        if digest(f) != k:
            raise ValueError(f)
    return pickle.loads(MODEL.read_bytes())


if __name__ == "__main__":
    main()

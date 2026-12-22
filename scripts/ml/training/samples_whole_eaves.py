"""Real imagery and defective input masks. Only the supplied outline is perturbed."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_whole_eaves as net
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_whole_eaves import WORK, verify


def encode(poly, shape):
    a = np.zeros(shape[:2], "uint8")

    def fill(pts, value):
        cv2.fillPoly(a, [np.rint(np.asarray(pts) * 16).astype("i")], value, shift=4)

    fill(poly["ring"], 1)
    for hole in poly["holes"]:
        fill(hole, 0)
    return a


def readchip(row):
    x = row["input"]
    rgb = np.array(archive.bank.image(x))
    size = max(rgb.shape[:2])
    s = min(1, 480 / size)
    y = encode(x["eave"], rgb.shape)
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y = cv2.resize(y, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return np.dstack((rgb, y))


def build(split):
    if split not in ("train", "calibration"):
        raise ValueError("Development imagery only")
    order = verify()[split]["indices"]
    rows = archive.data(split)
    path = WORK / (split + ".bin")
    if not path.exists():
        stage = path.with_suffix(".partial")
        info = []
        with ThreadPoolExecutor(7) as pool, stage.open("wb") as fout:
            for arr in pool.map(readchip, (rows[i] for i in order)):
                info.append([fout.tell(), *arr.shape[:2]])
                fout.write(arr.tobytes())
        stage.rename(path)
        save(
            path.with_suffix(".json"),
            dict(samples=info, sha=digest(path), code=digest(Path(__file__))),
        )
    print(split, len(order))


def open_set(split):
    path = WORK / (split + ".bin")
    info = read(path.with_suffix(".json"))
    if (
        digest(path) != info["sha"]
        or digest(Path(__file__)) != info["code"]
        or len(info["samples"]) != verify()[split]["n"]
    ):
        raise ValueError("Unbound samples")
    with path.open("rb") as f:
        return [
            np.frombuffer(f.read(h * w * 4), np.uint8).reshape(h, w, 4)
            for _, h, w in info["samples"]
        ]


def distort(y, rng, mode):
    a = y.copy()
    ys, xs = np.where(y)
    if len(xs) < 32:
        return a
    lo = np.array([xs.min(), ys.min()])
    hi = np.array([xs.max(), ys.max()])
    span = hi - lo
    if mode == "clip":
        axis = int(rng.integers(2))
        frac = rng.uniform(0.12, 0.41)
        s = a if axis == 0 else a.T
        if rng.random() < 0.5:
            s[: int(lo[1 - axis] + span[1 - axis] * frac)] = 0
        else:
            s[int(hi[1 - axis] - span[1 - axis] * frac) :] = 0
    elif mode == "hull":
        cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(a, [cv2.convexHull(max(cs, key=cv2.contourArea))], 1)
    elif mode in ("notch", "add"):
        c = max(
            cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
        )
        for _ in range(1 + int(rng.uniform() < 0.45)):
            pt = c[int(rng.integers(len(c))), 0]
            size = np.maximum(6, rng.uniform(0.14, 0.51, 2) * span)
            rect = cv2.boxPoints(
                (tuple(map(float, pt)), tuple(size), float(rng.uniform(0, 180)))
            ).astype("i")
            cv2.fillPoly(a, [rect], int(mode == "add"))
    elif mode == "rough":
        c = max(
            cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            key=cv2.contourArea,
        )
        q = cv2.approxPolyDP(c, float(rng.uniform(0.025, 0.10) * max(span)), True).reshape(-1, 2)
        if len(q) >= 3:
            q = np.rint(q + rng.normal(size=q.shape) * max(span) * 0.024).astype("i")
            a[:] = 0
            cv2.fillPoly(a, [q], 1)
    if a.sum() < 0.39 * y.sum() or a.sum() > 1.85 * y.sum():
        return y.copy()
    return a


def example(item):
    arr, seed = item
    rng = np.random.default_rng(seed)
    mode = rng.choice(
        ["clip", "notch", "add", "rough", "hull", "intact"], p=[0.25, 0.2, 0.16, 0.16, 0.09, 0.14]
    )
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    arr = np.ascontiguousarray(np.rot90(arr, int(rng.integers(4))))
    y = arr[:, :, 3].copy()
    if y.sum() < 8:
        raise ValueError("Small roof")
    a = distort(y, rng, mode)
    if mode != "intact" and rng.random() < 0.65:
        move = rng.normal(0, 2.0, 2)
        q = cv2.warpAffine(a, np.column_stack([np.eye(2), move]), a.shape[::-1])
        if q.sum() > 0.7 * a.sum():
            a = q
    mat = net.window(a)
    mat[:, :2] *= rng.uniform(0.93, 1.07)
    mat[:, 2] += rng.uniform(-6, 6, 2)
    rgb = net.warp(arr[:, :, :3], mat)
    rough = cv2.warpAffine(a, mat, (net.SIZE, net.SIZE), flags=cv2.INTER_NEAREST)
    true = cv2.warpAffine(y, mat, (net.SIZE, net.SIZE), flags=cv2.INTER_NEAREST)
    if rng.random() < 0.45:
        rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(0.55, 1.45))
    rgb = cv2.convertScaleAbs(rgb, alpha=rng.uniform(0.74, 1.24), beta=rng.uniform(-12, 14))
    return net.features(rgb, rough), np.stack([true, net.field(true)])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for s in ("train", "calibration"):
        build(s)

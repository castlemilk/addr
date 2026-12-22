"""Review only. Cross-date landmarks outside the candidate, including spatially held-out votes."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import predict_eave_pairs as old
from .capture_landmark_eaves import OUT, digest, read
from .register_eave_fascia import REG, channels
from .train_eave_observer import seal


def peak(image, tpl, x, y, d, g):
    h = tpl.shape[0] // 2
    crop = image[y - h - d : y + h + d + 1, x - h - d : x + h + d + 1]
    if crop.shape[:2] != (2 * (h + d) + 1,) * 2:
        return
    z = cv2.matchTemplate(crop, tpl, cv2.TM_CCORR_NORMED)
    j, i = np.unravel_index(z.argmax(), z.shape)
    if min(i, j, 2 * d - i, 2 * d - j) <= 0:
        return
    yy, xx = np.indices(z.shape)
    other = z[(xx - i) ** 2 + (yy - j) ** 2 > (0.52 / g) ** 2]
    score = z[j, i]
    margin = score - other.max()
    if score < 0.27 or margin < 0.033:
        return
    wt = np.exp(25 * (z[j - 1 : j + 2, i - 1 : i + 2] - score))
    a, b = np.indices((3, 3)) - 1
    return (
        np.array([i - d + (wt * b).sum() / wt.sum(), j - d + (wt * a).sum() / wt.sum()]),
        float(score),
        float(margin),
    )


def find(a, b, valid, roof, g):
    h, w = a.shape[:2]
    block = np.zeros((h, w), np.uint8)
    cv2.fillPoly(block, [np.rint(roof).astype("i")], 1)
    pad = round(1.75 / g)
    d = round(2.65 / g)
    guard = pad + d + 4
    # Keep both the template and the moving search clear of the building.
    allowed = cv2.erode(
        (1 - block) * valid,
        np.ones((guard * 2 + 1, guard * 2 + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    gray = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (5, 5), 1.15)
    points = cv2.goodFeaturesToTrack(gray, 160, 0.006, 3.4 / g, mask=allowed, blockSize=9)
    if points is None:
        return []
    ca, cb = channels(a), channels(b)
    pairs = []
    for pt in points:
        x, y = np.rint(pt[0]).astype(int)
        window = a[y - pad : y + pad + 1, x - pad : x + pad + 1].astype(float)
        green = window[:, :, 1] - 0.5 * (window[:, :, 0] + window[:, :, 2])
        if (green > 12).mean() > 0.32:
            continue
        t = ca[y - pad : y + pad + 1, x - pad : x + pad + 1]
        found = peak(cb, t, x, y, d, g)
        if found is None:
            continue
        xy, score, margin = found
        u, v = np.rint([x, y] + xy).astype(int)
        reverse = peak(ca, cb[v - pad : v + pad + 1, u - pad : u + pad + 1], x, y, d, g)
        if (
            reverse is None
            or np.linalg.norm(np.array([x, y]) + reverse[0] + xy - [u, v]) * g > 0.24
        ):
            continue
        pairs.append(dict(xy=[int(x), int(y)], shift=xy.tolist(), score=score, margin=margin))
    return pairs


def estimate(rows, g):
    if len(rows) < 4:
        return dict(state="too few landmarks")
    arr = np.array([r["shift"] for r in rows]) * g
    pos = np.array([r["xy"] for r in rows]) * g
    # Reserve roughly a third of separated landmarks, by position alone.
    ix = np.lexsort((pos[:, 0], pos[:, 1]))
    check = ix[1::3]
    fit = np.delete(ix, np.arange(1, len(ix), 3))
    delta = np.linalg.norm(arr[:, None] - arr, axis=2)
    support = delta[np.ix_(fit, fit)] < 0.43
    j = support.sum(1).argmax()
    keep = fit[support[j]]
    v = np.median(arr[keep], 0)
    err = np.linalg.norm(arr - v, axis=1)
    v = np.median(arr[fit][err[fit] < 0.43], 0)
    err = np.linalg.norm(arr - v, axis=1)
    good = fit[err[fit] < 0.45]
    hold = check[err[check] < 0.45]
    ids = np.r_[good, hold]
    spread = float(np.linalg.norm(np.ptp(pos[ids], axis=0)))
    rec = dict(
        state="conflict",
        estimate=v.tolist(),
        spread=spread,
        fit=good.tolist(),
        test=check.tolist(),
        support=hold.tolist(),
        testError=float(np.median(err[check])),
        priorError=float(np.median(np.linalg.norm(arr[check], axis=1))),
    )
    if (
        len(good) >= 3
        and len(good) >= len(fit) * 0.50
        and len(hold) >= max(1, len(check) * 0.5)
        and spread > 8
        and rec["testError"] <= 0.42
        and np.linalg.norm(v) < 2.5
    ):
        rec.update(state="supported", metres=v.tolist(), pixels=(v / g).tolist())
    return rec


def main():
    cv2.setNumThreads(1)
    previous = read(REG)
    if digest(REG) != read(REG.with_name("decision.json"))["files"][str(REG)]:
        raise ValueError("Registration drift")
    maps = {r["code"]: r for r in read(old.PRED) if r["kind"] == "local"}
    res = {}
    for key, kind, rgb, roof, g, sha, _ in old.previous.BASE.local():
        info = previous[key]
        path = Path("data/scenes") / info["scene"] / (info["source"] + ".png")
        if (
            kind != "local"
            or digest(path) != info["source"]
            or sha != info["sha"]
            or maps[key]["sha"] != sha
        ):
            raise ValueError(key)
        a = np.array(Image.open(path).convert("RGB"))
        mat = np.array(info["transform"])
        before = cv2.warpAffine(a, mat, rgb.shape[1::-1])
        valid = cv2.warpAffine(np.ones(a.shape[:2], np.uint8), mat, rgb.shape[1::-1])
        rows = find(before, rgb, valid, np.array(roof.exterior.coords), g)
        res[key] = dict(landmarks=rows, capture=info["source"], vicmap=sha, **estimate(rows, g))
    seal(OUT / "landmarks.json", res)
    print(len(res), sum(r["state"] == "supported" for r in res.values()))


if __name__ == "__main__":
    main()

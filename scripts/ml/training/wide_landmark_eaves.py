"""Second review, independent of the roof fit. Match long street details outside the footprint."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .register_landmark_eaves import OUT, REG, channels, digest, estimate, old, peak, read, seal


def wide(a, b, valid, p, g):
    mask = valid.copy()
    cv2.fillPoly(mask, [np.rint(p.exterior.coords).astype("i")], 0)
    pad, d = round(3.0 / g), round(2.65 / g)
    guard = pad + d + 3
    ok = cv2.erode(
        mask,
        np.ones((guard * 2 + 1, guard * 2 + 1), "uint8"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ca, cb = channels(a), channels(b)
    pairs = []
    for y in range(guard, a.shape[0] - guard, round(1.85 / g)):
        for x in range(guard, a.shape[1] - guard, round(1.85 / g)):
            if not ok[y, x]:
                continue
            s = np.s_[y - pad : y + pad + 1, x - pad : x + pad + 1]
            r = a[s].astype(float)
            if (r[:, :, 1] - (r[:, :, 0] + r[:, :, 2]) / 2 > 12).mean() > 0.30:
                continue
            f = peak(cb, ca[s], x, y, d, g)
            if not f:
                continue
            xy, score, margin = f
            u, v = np.rint([x, y] + xy).astype(int)
            back = peak(ca, cb[v - pad : v + pad + 1, u - pad : u + pad + 1], x, y, d, g)
            if back is None or np.linalg.norm([x, y] + back[0] + xy - [u, v]) * g > 0.19:
                continue
            pairs.append(dict(xy=[x, y], shift=xy.tolist(), score=score, margin=margin))
    chosen = []
    for m in sorted(pairs, key=lambda r: -r["score"] - 0.5 * r["margin"]):
        if any(np.linalg.norm(np.subtract(m["xy"], r["xy"])) * g < 6.05 for r in chosen):
            continue
        chosen.append(m)
    return chosen


def main():
    cv2.setNumThreads(1)
    prev = read(OUT / "landmarks.json")
    info = read(REG)
    out = {}
    for k, _, rgb, p, g, sha, _y in old.previous.BASE.local():
        row = prev[k]
        if row["state"] == "supported":
            out[k] = dict(method="corner", **row)
            continue
        m = info[k]
        image = Path("data/scenes") / m["scene"] / (m["source"] + ".png")
        if digest(image) != m["source"] or m["sha"] != sha:
            raise ValueError(k)
        a = np.array(Image.open(image).convert("RGB"))
        mat = np.array(m["transform"])
        valid = cv2.warpAffine(np.ones(a.shape[:2], "uint8"), mat, rgb.shape[1::-1])
        src = cv2.warpAffine(a, mat, rgb.shape[1::-1])
        rows = wide(src, rgb, valid, p, g)
        res = estimate(rows, g)
        if res["state"] == "supported" and len(res["support"]) >= 2 and res["testError"] <= 0.35:
            out[k] = dict(method="wide", landmarks=rows, capture=m["source"], vicmap=sha, **res)
        else:
            out[k] = dict(method="held", **row, wide=res)
    seal(OUT / "registration.json", out)
    print(len(out), sum(m["method"] == "wide" for m in out.values()))


if __name__ == "__main__":
    main()

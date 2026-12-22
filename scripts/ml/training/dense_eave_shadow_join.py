"""Second review-only registration using texture on opposite halves of the roof."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .collect_eave_shadow_join import OUT, archive, digest, old, read, save


def channels(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4") / 255
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    fine = blur - cv2.GaussianBlur(gray, (0, 0), 4.0)
    detail = fine / np.sqrt(0.0006 + cv2.GaussianBlur(fine * fine, (0, 0), 3))
    return np.stack(
        [detail, cv2.Sobel(detail, -1, 1, 0) / 4.0, cv2.Sobel(detail, -1, 0, 1) / 4.0], axis=-1
    ).astype("f4")


def register(a, b, ring, g):
    mask = np.zeros(a.shape[:2], "uint8")
    cv2.fillPoly(mask, [np.rint(ring).astype("i")], 1)
    # Discard the very edge. The eave search itself already used these pixels.
    m = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * g > 0.48
    y, x = np.where(m)
    if len(x) * g * g < 8:
        return dict(state="insufficient area")
    mid = np.array([x.mean(), y.mean()])
    radius = int(round(2.5 / g))
    lo = np.array([x.min(), y.min()])
    hi = np.array([x.max() + 1, y.max() + 1])
    if np.any(lo < radius) or np.any(hi + radius > a.shape[1::-1]):
        return dict(state="clipped")
    A = channels(a)[lo[1] : hi[1], lo[0] : hi[0]]
    B = channels(b)[lo[1] - radius : hi[1] + radius, lo[0] - radius : hi[0] + radius]
    yy, xx = np.indices(A.shape[:2])
    roi = m[lo[1] : hi[1], lo[0] : hi[0]]

    def vote(good):
        if good.sum() < 60:
            return (np.zeros(2), 0.0, 0.0)
        s = cv2.matchTemplate(B, A, cv2.TM_CCORR_NORMED, mask=good.astype("uint8"))
        s = np.nan_to_num(s, nan=-1.0, posinf=-1.0, neginf=-1.0)
        j, i = np.unravel_index(s.argmax(), s.shape)
        far = (np.indices(s.shape)[0] - j) ** 2 + (np.indices(s.shape)[1] - i) ** 2 > (
            0.55 / g
        ) ** 2
        return (
            np.array([i - radius, j - radius]) * g,
            float(s[j, i]),
            float(s[j, i] - s[far].max()),
        )

    d, score, margin = vote(roi)
    parts = [
        vote(roi & half)
        for bound in [xx + lo[0] < mid[0], yy + lo[1] < mid[1]]
        for half in [bound, ~bound]
    ]
    error = max(np.linalg.norm(dx - d) for dx, _, _ in parts)
    ok = score > 0.36 and margin > 0.08 and error < 0.35 and min(s for _, s, _ in parts) > 0.23
    return dict(
        delta=d.round(3).tolist(),
        score=round(score, 3),
        margin=round(margin, 3),
        spread=round(float(error), 3),
        state="supported" if ok else "unresolved",
        halves=[v.round(3).tolist() for v, _, _ in parts],
    )


def diagnose(v):
    d = v["texture"]
    if d["state"] == "supported":
        diff = np.linalg.norm(np.subtract(d["delta"], v["delta"]))
        return "consistent" if diff < 0.35 and np.linalg.norm(d["delta"]) > 0.35 else "mixed"
    if v["status"] == "corroborated":
        return "consistent"
    return "unresolved"


def original(row, v, x, book):
    image = Path("data/scenes") / x["scene"] / (x["sourceFrame"] + ".png")
    frame = book[row["code"]]["frame"]
    path = archive.prior.archive.parts.PREV / frame["src"]
    if digest(path) != v["sha"] or digest(image) != v["source"]:
        raise ValueError("Stale photo")
    b = np.asarray(Image.open(path).convert("RGB"))
    a = cv2.warpAffine(
        np.asarray(Image.open(image).convert("RGB")), np.asarray(v["transform"]), b.shape[1::-1]
    )
    return a, b


def run():
    cv2.setNumThreads(1)
    records = read(OUT / "registration.json")
    book = read(archive.prior.archive.parts.PREV / "predictions.json")["rows"]
    src = {a["id"]: a for a in read(archive.prior.score.LOCAL / "local-inputs.json")}
    for row in read(old.LOCAL):
        k = row["code"]
        if k not in records:
            continue
        v = records[k]
        if "transform" not in v:
            v["decision"] = "unresolved"
            continue
        a, b = original(row, v, src[k], book)
        v["texture"] = register(a, b, row["after"], row["g"])
        v["decision"] = diagnose(v)
    save(OUT / "dense.json", records)
    print(len(records))


if __name__ == "__main__":
    run()

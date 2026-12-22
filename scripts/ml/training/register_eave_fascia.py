"""Review only. Find capture disagreements independently of the survey or the proposed cut."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import freeze_eave_shadow_join as parent
from . import mooroolbark_vicmap_corpus as vic
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_eave_fascia import OUT

REG = OUT / "registration.json"


def channels(rgb):
    # Signed contrast and unsigned orientation, so an edge can match
    # across dates even when the shadow moves to the other side.
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4") / 255
    x = cv2.GaussianBlur(a, (0, 0), 1.1)
    dx = cv2.Sobel(x, -1, 1, 0) / 8.0
    dy = cv2.Sobel(x, -1, 0, 1) / 8.0
    s = np.sqrt(dx**2 + dy**2 + 0.0003)
    return np.stack(
        [dx / s, dy / s, (dx * dx - dy * dy) / (s * s), 2 * dx * dy / (s * s)], axis=-1
    )


def match(a, b, ring, g, available=None):
    if available is None:
        available = np.ones(a.shape[:2], np.uint8)
    m = np.zeros(a.shape[:2], "uint8")
    cv2.fillPoly(m, [np.array(ring).round().astype("i")], 1)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    band = (cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) * g <= 0.8) & (available > 0)
    y, x = np.where(band)
    if len(x) * g * g < 10:
        return dict(status="insufficient")
    radius = round(2 / g)
    left, t = x.min(), y.min()
    h, w = y.max() + 1, x.max() + 1
    if left < radius or t < radius or w + radius > b.shape[1] or h + radius > b.shape[0]:
        return dict(status="clipped")
    yy, xx = np.indices((h - t, w - left))
    f = channels(a)[t:h, left:w]
    dest = channels(b)[t - radius : h + radius, left - radius : w + radius]
    mask = band[t:h, left:w]

    def choose(use):
        if use.sum() * g * g < 4:
            return None
        s = cv2.matchTemplate(dest, f, cv2.TM_CCORR_NORMED, mask=use.astype("uint8"))
        s = np.nan_to_num(s, nan=-1, neginf=-1, posinf=-1)
        j, i = np.unravel_index(s.argmax(), s.shape)
        far = (np.indices(s.shape)[0] - j) ** 2 + (np.indices(s.shape)[1] - i) ** 2 > (
            0.5 / g
        ) ** 2
        if s[j, i] <= 0 or not far.any():
            return None
        return dict(
            px=[int(i - radius), int(j - radius)],
            score=round(float(s[j, i]), 4),
            margin=round(float(s[j, i] - s[far].max()), 4),
        )

    best = choose(mask)
    if not best:
        return dict(status="flat")
    core = choose((inside[t:h, left:w] * g > 0.52) & mask)
    halves = [
        choose(mask & sub)
        for side in (xx < np.median(x) - left, yy < np.median(y) - t)
        for sub in (side, ~side)
    ]

    def distance(v):
        return float(np.linalg.norm(np.subtract(v["px"], best["px"])) * g)

    close = [v for v in halves if v and distance(v) < 0.32 and v["score"] > 0.17]
    d = np.linalg.norm(best["px"]) * g
    state = "weak"
    if best["score"] > 0.24 and best["margin"] > 0.04 and len(close) >= 3:
        state = "offset" if d > 0.35 else "close"
    return dict(
        status=state,
        length=round(float(d), 3),
        agree=len(close),
        core=core,
        halves=halves,
        **best,
    )


def run():
    cv2.setNumThreads(1)
    items = archive.prior.run.supervisor.guides.first_rows()
    book = read(parent.FRAMES)["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    src = {a["id"]: a for a in read(parent.INPUTS)}
    out = {}
    for r in read(old.LOCAL):
        k = r["code"]
        x = src[k]
        base = items[k]["metadata"]["addr"]["base"]
        info = book[k]["frame"]
        path = old.original(r, book, wide)
        origin = np.asarray(info["bounds"][:2]) - r["pad"]
        img = Path("data/scenes") / x["scene"] / (x["sourceFrame"] + ".png")
        if not img.exists():
            out[k] = dict(status="no source", sha=r["sha"])
            continue
        if digest(img) != x["sourceFrame"] or not np.array_equal(
            origin + r["pad"] + info["offset"], x["bounds"][:2]
        ):
            raise ValueError("Frame mismatch")
        scene = vic.frame(x["scene"], base["modelSignature"], x["sourceFrame"])
        p = np.array([[0.0, 0.0], [800.0, 0.0], [0.0, 800.0]])
        mat = cv2.getAffineTransform(p.astype("f4"), (vic.world(p, scene) - origin).astype("f4"))
        a = np.asarray(Image.open(img).convert("RGB"))
        b = np.asarray(Image.open(path).convert("RGB"))
        before = cv2.warpAffine(a, mat, b.shape[1::-1])
        valid = cv2.warpAffine(np.ones(a.shape[:2], "uint8"), mat, b.shape[1::-1])
        fit = match(before, b, r["after"], r["g"], cv2.erode(valid, np.ones((13, 13), "uint8")))
        out[k] = dict(
            sha=r["sha"],
            source=x["sourceFrame"],
            scene=x["scene"],
            transform=mat.tolist(),
            size=list(a.shape[1::-1]),
            origin=origin.tolist(),
            **fit,
        )
    save(REG, out)
    from collections import Counter

    print(Counter(r["status"] for r in out.values()))


if __name__ == "__main__":
    run()

"""Independent image-only alignment audit. Never read these offsets during fitting."""

from pathlib import Path

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from .roof_redraw import LOCAL, OUT, digest, read, source, vic, write


def match(original, vicmap):
    h, w = original.shape
    shifts = []
    # Estimate translation independently on opposite halves of the source photo.
    for start, end in [(0, w // 2), (w // 2, w)]:
        left = original[:, start:end]
        right = vicmap[:, start : end + 32]
        valid = left > 0
        if np.mean(valid) < 0.85:
            return None
        corr = cv2.matchTemplate(right, left, cv2.TM_CCOEFF_NORMED)
        _, peak, _, xy = cv2.minMaxLoc(corr)
        if peak < 0.4 or max(abs(np.array(xy) - 16)) >= 16:
            return None
        shifts.append(np.array(xy) - 16)
    if np.linalg.norm(shifts[0] - shifts[1]) > 2.5:
        return None
    return np.mean(shifts, axis=0)


def run():
    items, _ = vic.history_items(None)
    aligned = {}
    inputs = {v["id"]: v for v in read(OUT / "annotations.json")["cases"]}
    for r in inputs.values():
        if r["scope"] != "edited":
            continue
        im, off = source(r, True)
        meta = items[r["item"]]["metadata"]["addr"]
        file = Path("data/scenes") / r["scene"] / (r["frame"] + ".png")
        if digest(file) != r["frame"]:
            raise ValueError("Photo changed")
        f = vic.frame(r["scene"], meta["base"]["modelSignature"], r["frame"])
        pts = vic.world([[0, 0], [100, 0], [0, 100]], f) - r["bounds"][:2]
        affine = np.column_stack(((pts[1:] - pts[0]).T / 100, pts[0]))
        x, y = off
        w, h = r["size"]
        raw = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        anchor = cv2.warpAffine(raw, affine, (w, h))
        search = cv2.cvtColor(im[y - 16 : y + h + 16, x - 16 : x + w + 16], cv2.COLOR_BGR2GRAY)
        move = match(anchor, search)
        if move is not None:
            aligned[r["id"]] = move
    results = []
    for q in read(LOCAL / "local-labels.json"):
        if q["id"] not in aligned:
            continue
        r = inputs[q["id"]]
        p = Polygon(r["annotations"][0]["ring"])
        ground = Polygon(q["ring"], q["holes"])
        dx, dy = aligned[q["id"]]
        shifted = translate(ground, dx, dy)

        def stats(z, p=p, g=r["g"]):
            return dict(
                iou=p.intersection(z).area / p.union(z).area,
                close=p.boundary.intersection(z.boundary.buffer(0.25 / g)).length / p.length,
            )

        results.append(
            dict(
                n=r["n"],
                id=q["id"],
                dx=dx,
                dy=dy,
                metres=float(np.hypot(dx, dy) * r["g"]),
                original=stats(ground),
                aligned=stats(shifted),
            )
        )
    print(len(results), np.median([v["metres"] for v in results]))
    for name in ("original", "aligned"):
        print(name, np.mean([[v[name]["iou"], v[name]["close"]] for v in results], 0))
    write(OUT / "alignment.json", dict(reviewOnly=True, individual=results))


if __name__ == "__main__":
    run()

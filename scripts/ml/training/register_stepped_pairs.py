"""Align a second dated orthophoto on independent image windows, using fixed crop locations."""

import argparse
import json

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from .small_eave_returns import digest, read, write
from .stepped_roof_samples import BERN, REPORT, SPLITS, WORK
from .swiss_valley_labels import verify


def register(primary, secondary, g):
    def edges(im):
        grey = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        grey = cv2.createCLAHE(2, (5, 5)).apply(grey)
        grey = cv2.GaussianBlur(grey, (3, 3), 0.8).astype(np.float32)
        return np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))

    base, other = map(edges, (primary, secondary))
    h, w = base.shape
    margin = int(np.ceil(1.8 / g))
    widths = np.array([w, h])
    shifts = []
    scores = []
    for x, y in ((0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70), (0.5, 0.5)):
        centre = np.array([x, y]) * widths
        radius = np.maximum(12, np.minimum(widths * 0.21, (widths - 2 * margin - 2) / 2)).astype(
            int
        )
        left, top = np.maximum(margin, np.floor(centre - radius).astype(int))
        right, bottom = np.minimum(widths - margin, np.ceil(centre + radius).astype(int))
        if min(right - left, bottom - top) < 18:
            continue
        a = base[top:bottom, left:right]
        search = other[top - margin : bottom + margin, left - margin : right + margin]
        score = cv2.matchTemplate(search, a, cv2.TM_CCOEFF_NORMED)
        _, value, _, loc = cv2.minMaxLoc(score)
        if value >= 0.30:
            shifts.append(np.array(loc) - margin)
            scores.append(value)
    if len(shifts) < 3:
        return None, dict(accepted=False, windows=len(shifts))
    shift = np.median(shifts, axis=0)
    residual = np.linalg.norm(shifts - shift, axis=1) * g
    agree = residual <= 0.46
    log = dict(
        accepted=bool(agree.sum() >= 3 and np.median(scores) >= 0.36),
        windows=len(shifts),
        agreeing=int(agree.sum()),
        medianScore=round(float(np.median(scores)), 3),
        medianResidualM=round(float(np.median(residual)), 3),
        shiftPixels=shift.tolist(),
    )
    if not log["accepted"]:
        return None, log
    # The second crop is sampled only inside its verified overlap; our 5 m
    # source margin exceeds the maximum shift and the comparison band.
    moved = cv2.warpAffine(
        secondary,
        np.array([[1, 0, -shift[0]], [0, 1, -shift[1]]], np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(moved), log


def prepare(split):
    zone, tiles = SPLITS[split]
    folder = WORK / "thun" if zone == "thun" else BERN / zone / "unseen"
    second = read(REPORT / "second-aerial-sources.json")["tiles"]
    if split == "confirmation":
        folder = WORK / "confirm-source"
        second = read(REPORT / "confirmation-second-aerial.json")["tiles"]
    rows = read(WORK / split / "inputs.json")
    result = {}
    for tile in tiles:
        next_path = WORK / "second" / (tile + ".tif")
        verify(next_path, second[tile])
        geo = dict(json.loads((folder / (tile + ".roofs.json")).read_bytes()))
        with rasterio.open(next_path) as src:
            for row in (r for r in rows if r["tile"] == tile):
                uid, g = row["id"], row["g"]
                p = Image.open(WORK / split / (uid + ".png")).convert("RGB")
                # Crop locations come from the same fixed geographic window as the primary.
                xy = np.array(geo[uid])[:, :, :2].reshape(-1, 2)
                lo = np.floor((np.array([xy[:, 0].min(), 1000 - xy[:, 1].max()]) - 5) / g)
                win = Window(*(lo * g * 10), *(np.array(p.size) * g * 10))
                second_rgb = np.moveaxis(
                    src.read(
                        (1, 2, 3),
                        window=win,
                        out_shape=(3, p.height, p.width),
                        resampling=Resampling.average,
                    ),
                    0,
                    2,
                )
                aligned, meta = register(np.asarray(p), second_rgb, g)
                if aligned:
                    file = WORK / split / (uid + "-paired.png")
                    aligned.save(file)
                    meta["sha256"] = digest(file)
                result[uid] = meta
    write(WORK / split / "views.json", result)
    print(
        split, "accepted", sum(v["accepted"] for v in result.values()), "/", len(result), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("validation", "test", "junctions", "confirmation"))
    prepare(p.parse_args().split)

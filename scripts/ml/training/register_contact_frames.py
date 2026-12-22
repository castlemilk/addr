"""Recover chip georeferencing, without reference polygons, from the source aerial."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from .contact_heights import ORIGINS, WORK, frames, large, read, write


def locate(src, preview, path):
    im = cv2.imread(str(path))[:, :, 1]
    h, w = im.shape
    best = (-1, None)
    for step in (12, 6):
        if step not in preview:
            n = round(8000 / step)
            preview[step] = src.read(2, out_shape=(n, n), resampling=Resampling.average)
        thumb = preview[step]
        patch = cv2.resize(im, (round(w / step), round(h / step)), interpolation=cv2.INTER_AREA)
        _, _, _, loc = cv2.minMaxLoc(cv2.matchTemplate(thumb, patch, cv2.TM_CCOEFF_NORMED))
        xy = np.round(np.array(loc) * 8000 / len(thumb)).astype(int)
        lo = np.maximum(0, xy - 30)
        hi = np.minimum(8000, xy + [w, h] + 30)
        a, b = hi - lo
        if a < w or b < h:
            continue
        scene = src.read(
            2,
            window=Window(*(lo * 1.25), a * 1.25, b * 1.25),
            out_shape=(b, a),
            resampling=Resampling.average,
        )
        _, fit, _, fine = cv2.minMaxLoc(cv2.matchTemplate(scene, im, cv2.TM_CCOEFF_NORMED))
        if fit > best[0]:
            best = (fit, (lo + fine).tolist())
        if fit > 0.98:
            break
    return dict(lo=best[1], fit=best[0], source="photo")


def tile(job):
    t, rows = job
    dest = ORIGINS / (t + ".json")
    if dest.exists():
        return read(dest)
    cv2.setNumThreads(1)
    out = {}
    f = rows[0][1]
    wider = large.DIR / (t + "-inputs.json")
    frames_path = WORK / (t + "-inputs.json")
    archived = frames_path if frames_path.exists() else wider
    sha = {}
    if archived.exists():
        sha = {r["uid"]: r["sha"] for r in read(archived)["items"]}
        mesh = dict(read(f.with_name(t + ".roofs.json")))
    cache = {}
    with rasterio.open(f) as src:
        if (
            (src.bounds.left, src.bounds.bottom) != tuple(int(k) * 1000 for k in t.split("-"))
            or src.res != (0.1, 0.1)
            or src.crs.to_epsg() != 2056
        ):
            raise ValueError("Wrong frame")
        for uid, _, ph in rows:
            if uid in out:
                continue
            if uid not in sha:
                out[uid] = locate(src, cache, ph)
                continue
            # Reconstruct the original RGB window only. Require a byte-exact photo match.
            start = large.surface(mesh[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            lo = np.floor(np.array(start.bounds[:2]) + [0, 8000] - 120)
            w, h = (np.ceil(np.array(start.bounds[2:]) + [0, 8000] + 120) - lo).astype(int)
            win = Window(*(lo * 1.25), w * 1.25, h * 1.25)
            rgb = src.read(
                (1, 2, 3), window=win, out_shape=(3, h, w), resampling=Resampling.average
            )
            if hashlib.sha256(np.moveaxis(rgb, 0, 2).tobytes()).hexdigest() != sha[uid]:
                raise ValueError("Not the archived crop")
            out[uid] = dict(lo=lo.tolist(), fit=1, source="exact")
    write(dest, out)
    return out


if __name__ == "__main__":
    ORIGINS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        count = bad = 0
        for i, rec in enumerate(pool.map(tile, frames().items())):
            count += len(rec)
            bad += sum(r["fit"] < 0.95 for r in rec.values())
            if i % 20 == 0:
                print(i, count, bad, flush=True)
        print(count, bad)

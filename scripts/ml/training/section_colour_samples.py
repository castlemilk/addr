"""Extract aligned colour strips from original aerials for a second, pixel-based vote."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import union_all
from shapely.geometry import shape

from . import extra_lower_sections as extra
from .lower_section_neighbours import locations
from .predict_shadow_eaves import image, write
from .section_rank_data import CACHE, TESTS, bank, digest, large, read


def chips(rgb, q, g):
    """Always sample from one metre inside the main roof to beyond the far edge."""
    a, b, c, d = np.transpose(np.asarray(q), (1, 0, 2))

    def axis(vec):
        dist = 1.25 / (np.linalg.norm(vec, axis=1) * g)
        return (
            np.column_stack(
                [
                    np.linspace(-1, -0.1, 5)[None, :] * dist[:, None],
                    np.linspace(0, 1, 22)[None, :].repeat(len(q), 0),
                    1 + np.linspace(0.1, 1, 5)[None, :] * dist[:, None],
                ]
            )[:, :, None]
            * vec[:, None]
        )

    xy = a[:, None, None] + axis(d - a)[:, None, :] + axis(b - a)[:, :, None]
    return cv2.remap(
        rgb,
        xy.reshape(len(q), -1, 2).astype("f4"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1, 32, 32, 3)


def supplement(job):
    cv2.setNumThreads(1)
    r, q, n = job
    g = r["metresPerPixel"]
    rings = [shape(v["outline"]).buffer(0) for v in q["levels"]]
    full = union_all(rings)
    top = max(rings, key=lambda z: z.area).simplify(0.12 / g)
    rgb = np.asarray(image(r))
    lines = bank.segments(rgb, g)
    parts = [
        patch
        for p in (top, full.simplify(0.12 / g))
        for _, patch, _ in bank.roof.offers(p, rgb, g, lines)
    ]
    if len(parts) != n:
        raise ValueError("Changed training group")
    return chips(rgb, parts, g)


def regular(group):
    src = read(bank.WORK / (group + "-images.json"))["photos"]
    rows, _ = bank.load(group)
    for r in rows:
        if not r["count"]:
            continue
        rgb = np.asarray(image(dict(id=r["uid"], image=src[r["uid"]])))
        yield chips(rgb, r["q"], 0.125)


def wide_chips(job):
    # Re-open the exact verified crop. Only the window and hash are used.
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    tile, path, source = job
    cv2.setNumThreads(1)
    mesh = dict(read(path))
    data = read(source)
    tiff = path.with_name(tile + ".tif")
    if digest(tiff) != data["photo"]:
        raise ValueError("Photo changed")
    out = []
    with rasterio.open(tiff) as raster:
        for r in data["items"]:
            if not r["q"]:
                continue
            p = large.surface(mesh[r["uid"]], np.zeros(2), 0.125)[0][2].simplify(0.96)
            lo = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
            hi = np.ceil(np.array(p.bounds[2:]) + [0, 8000] + 120)
            w, h = (hi - lo).astype(int)
            crop = Window(*(lo * 1.25), w * 1.25, h * 1.25)
            rgb = np.moveaxis(
                raster.read(
                    (1, 2, 3), window=crop, out_shape=(3, h, w), resampling=Resampling.average
                ),
                0,
                2,
            ).copy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                raise ValueError("Wrong window")
            out.append(chips(rgb, r["q"], 0.125))
    return np.vstack(out)


def save(group, iterable):
    x = np.vstack(list(iterable))
    path = CACHE / (group + "-pixels.npy")
    np.save(path, x)
    print(group, x.shape)
    write(CACHE / (group + "-pixels.json"), dict(sha=digest(path), code=digest(Path(__file__))))


def load(group):
    path = CACHE / (group + "-pixels.npy")
    mark = read(CACHE / (group + "-pixels.json"))
    if mark["sha"] != digest(path) or mark["code"] != digest(Path(__file__)):
        raise ValueError("Changed pixel sampling")
    return np.load(path, mmap_mode="r")


def local():
    source = read(bank.SOURCE / "local.json")["rows"]
    for r in read(CACHE / "local.json"):
        if not r["count"]:
            continue
        path = bank.SOURCE / "chips" / (r["uid"] + ".png")
        if digest(path) != source[r["uid"]]["photo"]:
            raise ValueError("Changed local pixels")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        yield chips(rgb, r["q"], r["g"])


def collect():
    cv2.setNumThreads(1)
    maps = locations()
    with ProcessPoolExecutor(4) as pool:
        extra_jobs = {r["id"]: (r, q) for r, q in extra.items()}
        batch = read(bank.WORK / "additional.json")["data"]
        jobs = [(*extra_jobs[r["uid"]], r["count"]) for r in batch]
        pending = pool.map(supplement, jobs, chunksize=12)
        save("train", regular("train"))
        save("additional", pending)
        for group in ("wide-train", "wide-calibration", "wide"):
            root = bank.WORK / group
            jobs = [
                (tile, maps[tile][0], root / (tile + "-inputs.json"))
                for tile, *_ in read(root / "manifest.json")["tiles"]
            ]
            pending = pool.map(wide_chips, jobs)
            if group == "wide-calibration":
                save("calibration", regular("calibration"))
            if group == "wide":
                for key in TESTS:
                    save(key, regular(key))
                save("local", local())
            save(group, pending)


if __name__ == "__main__":
    collect()

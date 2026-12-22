"""Reserve unused roof IDs on archived Swiss tiles. Release only the RGB to a blind reader."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import box
from shapely.affinity import translate

from . import check_photo_alignment as audit
from .lower_section_neighbours import mapped
from .train_valleys import register_eaves

ROOT = audit.ROOT
SURFACES = ROOT.parent.parent / "surface"
OUT = Path("docs/roof-model-loops/eave-evidence")
CACHE = Path(".run/roof-model-loop/eave-evidence")
PARENT = "292aa1b5c842aeb330b94a705cd2d29bda9cc2b649f719282f7e549d7445dc71"
TEST = ("Olten", "Rapperswil", "Liestal", "Zofingen")
G = 0.1
read, digest, save = audit.read, audit.digest, audit.save


def parent():
    audit.verify()
    if digest(audit.OUT / "locked.json") != PARENT:
        raise ValueError("Unknown optical assessment")


def eligible(site, excluded):
    """Select by archived shape and room around the crop. Never inspect RGB to pick cases."""
    for f in sorted((ROOT / site).glob("*.tif")):
        if not (SURFACES / (f.stem + ".tif")).exists():
            continue
        for uid, raw in read(f.with_name(f.stem + ".roofs.json")):
            if len(raw) > 36 or uid in excluded:
                continue
            pts = np.asarray(raw)[:, :, :2].reshape(-1, 2)
            margin = min(pts.min(), 1000 - pts.max())
            if margin < 6.5 or min(np.ptp(pts, axis=0)) < 4.5:
                continue
            levels = audit.levels.surface(raw, np.zeros(2), G)
            if len(levels) != 1:
                continue
            p = levels[0][2].simplify(0.12 / G)
            if (
                p.geom_type != "Polygon"
                or p.interiors
                or not p.is_valid
                or len(p.exterior.coords) != 5
            ):
                continue
            xy = np.diff(np.asarray(p.exterior.coords), axis=0)
            size = p.area * G**2
            if not 31 <= size <= 370 or np.min(np.linalg.norm(xy, axis=1)) * G < 4.2:
                continue
            axes = xy / np.linalg.norm(xy, axis=1)[:, None]
            if np.abs((axes * np.roll(axes, 1, axis=0)).sum(1)).max() > 0.025:
                continue
            seed = hashlib.sha256(("span-v1:" + uid).encode()).hexdigest()
            yield seed, f, uid, p, size >= 45


def crop_box(p):
    bounds = np.array(p.bounds) + [0, 10000, 0, 10000]
    low, high = bounds.reshape(2, 2)
    pad = min(120, int(min(low.min(), 10000 - high.max())) - 1)
    left, t = np.floor(low - pad).astype(int)
    r, b = np.ceil(high + pad).astype(int)
    return int(left), int(t), int(r), int(b)


def choose(towns, large=4, small=2):
    seen = {
        f.stem
        for folder in (ROOT.parent / "photos", ROOT.parent.parent / "chips")
        for f in folder.glob("*.png")
    }
    seen.update(r["uid"] for r in read(audit.OUT / "checks.json"))
    used = []
    for site in towns:
        need = {True: large, False: small}
        for seed, f, uid, p, big in sorted(eligible(site, seen)):
            if not need[big] or uid in seen:
                continue
            x, y = map(int, f.stem.split("-"))
            extent = translate(box(*crop_box(p)), x * 10000, -(y + 1) * 10000)
            if any(extent.intersects(prev) for prev in used):
                continue
            used.append(extent)
            seen.add(uid)
            need[big] -= 1
            yield seed, f, uid, p
            if not any(need.values()):
                break
        if any(need.values()):
            raise ValueError((site, need))


def check_grid(src, tile, spacing):
    x, y = (int(t) * 1000 for t in tile.split("-"))
    if (
        src.crs.to_epsg() != 2056
        or src.res != (spacing, spacing)
        or tuple(src.bounds) != (x, y, x + 1000, y + 1000)
        or src.transform.b != 0
        or src.transform.d != 0
        or src.transform.e >= 0
        or src.transform.a <= 0
    ):
        raise ValueError("Misregistered raster")


def load_height(tile):
    path = SURFACES / (tile + ".tif")
    spec = read(path.with_suffix(".json"))
    if spec["sha256"] != digest(path):
        raise ValueError("Wrong height file")
    with rasterio.open(path) as src:
        check_grid(src, tile, 0.5)
        return src.read(1, masked=True).astype("f4").filled(np.nan), spec["sha256"]


def reserve():
    parent()
    if (OUT / "allocation.json").exists():
        raise ValueError("Already reserved")
    folder = CACHE / "blind"
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    known = {row["sha"] for row in read(audit.OUT / "checks.json")}
    verified = {}
    sorted_cases = sorted(choose(TEST))
    for i, (_, f, uid, p) in enumerate(sorted_cases, 1):
        code = f"R{i:02d}"
        t = f.stem
        if t not in verified:
            _, zsha = load_height(t)
            sha = digest(f)
            if read(f.with_suffix(".source.json"))["sha256"] != sha:
                raise ValueError("Unverified source photo")
            verified[t] = dict(height=zsha, photo=sha)
        left, top, r, b = crop_box(p)
        with rasterio.open(f) as src:
            check_grid(src, t, G)
            rgb = np.moveaxis(
                src.read((1, 2, 3), window=Window(left, top, r - left, b - top)), 0, 2
            ).copy()
        sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        if sha in known:
            raise ValueError("Duplicate capture")
        known.add(sha)
        frame = np.array([-left, 10000 - top]) - 0.5
        delta = register_eaves(Image.fromarray(rgb), translate(p, *frame), G)
        outline = translate(p, *(frame + delta))
        neighbours, mesh_sha = mapped(
            f.with_name(t + ".roofs.json"), {uid: (frame + delta, np.array(rgb.shape[1::-1]), G)}
        )
        if not cv2.imwrite(str(folder / (code + ".png")), rgb[:, :, ::-1]):
            raise OSError(code)
        items.append(
            dict(
                code=code,
                uid=uid,
                sha=sha,
                site=f.parent.name,
                tile=t,
                origin=[left * G, top * G],
                offset=delta.tolist(),
                wkt=outline.wkt,
                neighbours=[q for _, q in neighbours[uid]],
                mesh=mesh_sha,
            )
        )
    save(OUT / "allocation.json", dict(items=items, sources=verified, parent=PARENT))
    print(len(items), "originals from", len(verified), "tiles")


if __name__ == "__main__":
    reserve()

"""Mine independently observed folds from the Victorian government's colourised roof survey."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import laspy
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from shapely.affinity import translate
from shapely.geometry import shape

from .. import evaluate_valleys as benchmark
from ..experiments.roof_benchmark import surface
from ..scene_training import atomic_json
from ..segmentation import mask_to_polygons
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

ROOT = Path(".run/victoria-roof-survey")
OUT = Path("docs/mooroolbark-residential/roof-faces-v32.1")
SOURCE = "https://cip-data-samples.s3.ap-southeast-2.amazonaws.com/elevation/projects/2018-19_3d-regional-towns_lidar/2018-19_3d-regional-towns_sample.zip"
G = 0.4
SPLIT = {"e439n5976": "train", "e439n5977": "train", "e440n5976": "validation", "e440n5977": "test"}
KINDS = ("ridge", "hip", "valley", "apex")


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "wangaratta.zip"
    if not path.is_file():
        from shutil import copyfileobj

        with urlopen(SOURCE, timeout=90) as src, path.with_suffix(".partial").open("wb") as dst:
            copyfileobj(src, dst)
        path.with_suffix(".partial").replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != "c06ceffb258cbfcd8033028a62e94def":
            raise ValueError("Victorian survey source changed")
    with ZipFile(path) as z:
        files = []
        for member in z.namelist():
            if (
                member.startswith("ahd_laz/")
                and member.endswith(".copc.laz")
                and Path(member).name.split("_")[0] in SPLIT
            ):
                if not (ROOT / member).is_file():
                    z.extract(member, ROOT)
                files.append(ROOT / member)
    if len(files) != 4:
        raise ValueError("Different survey tiles")
    return sorted(files)


def inputs(path):
    pix = 2500
    count = np.zeros(pix * pix, np.uint32)
    channels = np.zeros((3, pix * pix), np.uint32)
    building = []
    with laspy.open(path) as survey:
        xmin, ymin = survey.header.mins[:2]
        for batch in survey.chunk_iterator(700000):
            x = np.clip(((np.asarray(batch.x) - xmin) / G).astype(int), 0, pix - 1)
            y = np.clip(((ymin + 1000 - np.asarray(batch.y)) / G).astype(int), 0, pix - 1)
            index = y * pix + x
            first = np.asarray(batch.return_number) == 1
            ci = index[first]
            np.add.at(count, ci, 1)
            for i, ch in enumerate(("red", "green", "blue")):
                np.add.at(channels[i], ci, (np.asarray(getattr(batch, ch))[first] >> 8))
            use = (np.asarray(batch.classification) == 6) & first
            building.append(
                np.column_stack(
                    [
                        x[use],
                        y[use],
                        np.asarray(batch.z)[use],
                        np.asarray(batch.point_source_id)[use],
                    ]
                ).astype(np.float32)
            )
    image = (channels / np.maximum(1, count)).T.astype(np.uint8).reshape(pix, pix, 3)
    pts = np.concatenate(building)
    x, y = pts[:, :2].astype(int).T
    mask = np.zeros((pix, pix), np.uint8)
    mask[y, x] = 1
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = ids[y, x]
    order = np.argsort(keep, kind="stable")
    tile = path.name.split("_")[0]
    candidates = []
    for idx, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if (
            not 60 <= area * G**2 <= 610
            or min(width, height) * G < 4
            or max(width, height) * G > 48
        ):
            continue
        box = max(width, height) + 14
        x0 = left - (box - width) // 2
        y0 = top - (box - height) // 2
        if min(x0, y0) < 8 or max(x0 + box, y0 + box) >= pix - 8:
            continue
        uid = f"{tile}-x{left}-y{top}"
        candidates.append((hashlib.sha256(uid.encode()).hexdigest(), uid, idx, x0, y0, box))
    sorted_ids = keep[order]
    for _, uid, idx, x0, y0, box in sorted(candidates)[:220]:
        sel = order[np.searchsorted(sorted_ids, idx) : np.searchsorted(sorted_ids, idx + 1)]
        p = pts[sel]
        sources, counts = np.unique(p[:, 3].astype(int), return_counts=True)
        if len(sources) < 2 or np.sort(counts)[-2] < 80:
            continue
        take = np.argsort(-counts)[:2]
        crop = (ids[y0 : y0 + box, x0 : x0 + box] == idx).astype(np.uint8)
        shapes = mask_to_polygons(crop, min_area_px=40, simplify_px=0.65)
        if not shapes:
            continue
        roof = max(shapes, key=lambda q: q.area)
        z = []
        for group in sources[take]:
            a = p[p[:, 3] == group]
            ix = (a[:, 1].astype(int) - y0) * box + (a[:, 0].astype(int) - x0)
            n = np.bincount(ix, minlength=box * box)
            val = np.bincount(ix, weights=a[:, 2], minlength=box * box) / np.maximum(n, 1)
            val[n == 0] = np.nan
            z.append(val.reshape(box, box))
        if min(np.isfinite(a).sum() for a in z) < roof.area * 0.31:
            continue
        photo = image[y0 : y0 + box, x0 : x0 + box].copy()
        blank = count.reshape(pix, pix)[y0 : y0 + box, x0 : x0 + box] == 0
        near = ndimage.distance_transform_edt(blank, return_distances=False, return_indices=True)
        photo[blank] = photo[tuple(near[:, blank])]
        yield (
            uid,
            Image.fromarray(photo),
            roof,
            z,
            sources[take].tolist(),
            [float(xmin + x0 * G), float(ymin + 1000 - y0 * G)],
        )


def vectors(height, roof):
    survey = surface.extract(height, surface.local_geometry(roof, len(height), G), G)
    candidates = {k: [] for k in KINDS}
    for r in survey["features"]:
        if r["kind"] not in candidates:
            continue
        # surface.grid uses cell centres. Our image and polygon coordinates
        # use pixel centres at integer locations.
        geom = translate(
            surface.pixel_geometry(shape(r["geometry"]), len(height), G), xoff=-0.5, yoff=-0.5
        )
        pts = np.asarray(geom.coords)
        candidates[r["kind"]].append(
            (pts[0] if r["kind"] == "apex" else pts[[0, -1]]).round(5).tolist()
        )
    return candidates


def matched(k, one, two):
    a = np.asarray(one) * G
    b = np.asarray(two) * G
    if not (len(a) and len(b)):
        return []
    if k == "apex":
        d = np.linalg.norm(a[:, None] - b, axis=2)
        ok = d <= 0.5
        i, j = linear_sum_assignment(
            ok * (max(d.shape) + 1) + np.where(ok, 1 - d / 0.5, 0), maximize=True
        )
        return [(x, y) for x, y in zip(i, j, strict=True) if ok[x, y]]
    return benchmark.line_match_pairs(a.tolist(), b.tolist())


def pack(path):
    cv2.setNumThreads(1)
    tile = path.name.split("_")[0]
    folder = ROOT / "cases" / tile
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "measurements.json.gz"
    identity = dict(
        source=digest(path), extractor=digest(__file__), planes=digest(surface.__file__)
    )
    if marker.exists():
        data = saved(marker)
        if data["identity"] == identity:
            return data["rows"]
    rows = []
    for uid, im, roof, z, strip, origin in inputs(path):
        one, two = [vectors(h, roof) for h in z]
        joint = {k: [one[k][i] for i, _ in matched(k, one[k], two[k])] for k in KINDS}
        im.save(folder / (uid + ".png"))
        rows.append(
            dict(
                id=uid,
                source=tile,
                split=SPLIT[tile],
                strips=strip,
                originMGA55=origin,
                g=G,
                photo=digest(folder / (uid + ".png")),
                ring=np.asarray(roof.exterior.coords[:-1]).tolist(),
                holes=[np.asarray(h.coords[:-1]).tolist() for h in roof.interiors],
                first=one,
                second=two,
                agreed=joint,
            )
        )
    compressed(marker, dict(identity=identity, rows=rows))
    print(tile, len(rows), {k: sum(len(r["agreed"][k]) for r in rows) for k in KINDS}, flush=True)
    return rows


def run():
    paths = prepare()
    with ProcessPoolExecutor(4) as ex:
        rows = [r for block in ex.map(pack, paths) for r in block]
    compressed(OUT / "victorian-fold-labels.json.gz", rows)
    card = dict(
        source=SOURCE,
        archive=digest(ROOT / "wangaratta.zip"),
        date="2019-10-07",
        site="Wangaratta",
        split=SPLIT,
        extraction=digest(__file__),
        labels=digest(OUT / "victorian-fold-labels.json.gz"),
        imagery="RGB of first returns rasterized at 0.4 m; elevations excluded from input colour",
        counts={},
    )
    for split in ("train", "validation", "test"):
        grp = [r for r in rows if r["split"] == split]
        card["counts"][split] = dict(
            roofs=len(grp), **{k: sum(len(r["agreed"][k]) for r in grp) for k in KINDS}
        )
    atomic_json(OUT / "victorian-survey.json", card)
    print(json.dumps(card["counts"]), flush=True)


if __name__ == "__main__":
    run()

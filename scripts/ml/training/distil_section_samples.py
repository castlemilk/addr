"""Only this fitting stage reads laser elevations. The network never gets a height input."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from shapely import area, from_wkt, intersection, polygons

from ..roof_section_choice import ranks
from ..roof_student_patch import photograph, window
from .contact_heights import ORIGINS, SOURCES
from .student_roof_data import DEST, WORK, G, digest, prev, read, write

SAMPLES = WORK / "fit"


def teacher(h, grid, offset):
    p = ((grid + 0.5 + offset) * G / 0.5 - 0.5).astype("f4")
    a = cv2.remap(h, p, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9000)
    if np.ptp(a) > 100 or not np.isfinite(a).all() or a.min() < -500:
        return None
    mid = a[20:44, 20:44]
    ref = np.median(mid)
    centered = (a - ref).clip(-5, 5)
    # At the join and outside all three other edges. A high roof beside a paved yard has a
    # step but lacks the far drop. An alley gives a trough at the join.
    join = a[7:13, 19:45].mean(0)
    front = a[21:27, 19:45].mean(0)
    back = a[37:43, 19:45].mean(0)
    out = a[53:60, 19:45].mean(0)
    left = a[20:44, 20:25].mean(1) - a[20:44, 5:11].mean(1)
    right = a[20:44, 39:44].mean(1) - a[20:44, 53:59].mean(1)
    outer = back - out
    rise = join - front
    gap = np.minimum(join, front) - a[13:21, 19:45].min(0)
    side = sorted([(left > 1.4).mean(), (right > 1.4).mean()])
    heights = [
        (outer > 1.4).mean(),
        (rise > 0.85).mean(),
        (gap > 0.75).mean(),
        np.mean(np.abs(mid - ref) < 0.50),
        ((rise > 1.0) & (outer > 1.35) & (gap < 0.7)).mean(),
        *side,
        np.clip(np.median(outer) / 5, 0, 1),
        np.clip(np.median(rise) / 7, 0, 1),
        (np.abs(front - back) < 0.55).mean(),
    ]
    return np.r_[
        heights, cv2.resize(centered, (8, 8), interpolation=cv2.INTER_AREA).ravel() / 5
    ].astype("f4")


def samples(job):
    t, checks, *_ = job
    cv2.setNumThreads(1)
    dst = SAMPLES / (t + ".npz")
    if dst.exists():
        return digest(dst)
    locations = read(ORIGINS / (t + ".json")) if (ORIGINS / (t + ".json")).exists() else {}
    items, _, _ = prev.inputs(t, checks)
    truth = prev.labels(t, checks)
    scores = np.load(prev.WORK / (t + "-a.npy"))
    x, y, group = [], [], []
    if locations:
        source = read(SOURCES)["tiles"][t]
        if digest(Path(source["path"])) != source["sha256"]:
            raise ValueError("Wrong teacher")
        with rasterio.open(source["path"]) as z:
            h = z.read(1, masked=True).astype("f4").filled(np.nan)
    k = 0
    rng = np.random.default_rng(int(t.replace("-", "")))
    for r, target in zip(items, truth, strict=True):
        uid = r["uid"]
        n = len(r["q"])
        z = ranks(scores[k : k + n])
        k += n
        if n == 0 or uid not in locations:
            continue
        if uid != target["uid"]:
            raise ValueError("Target mismatch")
        origin = np.array(locations[uid]["lo"])
        if locations[uid]["fit"] < 0.95:
            continue
        file = prev.WORK / "chips" / (uid + ".png")
        rgb = cv2.imread(str(file))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
            raise ValueError("Changed training image")
        missed = from_wkt(target["reference"]).difference(from_wkt(r["p"]))
        pieces = polygons(r["q"])
        hit = area(intersection(pieces, missed))
        precision = hit / area(pieces)
        recall = hit / max(1e-5, missed.area)
        order = np.argsort(-z, kind="stable")
        # Hard negatives from the high-ranked edge, other orientations and nearby returns.
        selected = set(order[:2].tolist())
        for edge in set(r["edges"]):
            candidate = order[np.array(r["edges"])[order] == edge]
            if len(candidate):
                selected.add(int(candidate[0]))
        selected = set(sorted(selected, key=lambda j: (-z[j], j))[:5])
        if missed.area:
            for criteria, limit in ((np.minimum(recall, precision), 14), (precision, 6)):
                good = np.flatnonzero(criteria >= 0.4)
                selected.update(
                    rng.choice(good, size=min(len(good), limit), replace=False).tolist()
                )
        for j in sorted(selected):
            grid = window(r["q"][j], G)
            label = teacher(h, grid, origin)
            if label is None:
                continue
            x.append(photograph(rgb, grid))
            y.append(np.r_[precision[j], recall[j], label].astype("f4"))
            group.append(uid)
    if len(scores) != k:
        raise ValueError("Rank row mismatch")
    np.savez(
        dst,
        x=np.asarray(x, dtype="u1").reshape(-1, 64, 64, 3),
        y=np.asarray(y, dtype="f4").reshape(-1, 76),
        ids=group,
    )
    return digest(dst)


def run():
    SAMPLES.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    data = prev.manifest("fit")
    with ProcessPoolExecutor(4) as pool:
        check = {rec[0]: ds for rec, ds in zip(data, pool.map(samples, data), strict=True)}
    write(
        DEST / "teaching.json",
        dict(
            parts=check,
            split=digest(prev.WORK / "fit.json"),
            laser=digest(SOURCES),
            code=digest(Path(__file__)),
        ),
    )
    y = np.vstack([np.load(SAMPLES / (t + ".npz"))["y"] for t in check])
    print("aligned", len(y), "matches", int((y[:, :2].min(1) >= 0.65).sum()))


if __name__ == "__main__":
    run()

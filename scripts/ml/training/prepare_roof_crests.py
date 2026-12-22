"""Register continuous crests in surveyed roof faces and laser-classified image lines."""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import line_merge, union_all
from shapely.geometry import LineString, shape

from ..direct_valleys import roof_chip
from ..experiments.roof_benchmark.surface import apices, feature
from ..fold_retrace import extract
from . import heldout_linz_branches as linz
from . import swiss_valley_labels as swiss
from . import train_fold_retrace as nz
from . import valley_trace_regions as benchmark
from .train_valley_branches import CACHE
from .train_valley_junctions import registered_roofs
from .valley_endpoint_cases import batches, bern_sets, nz_sets

WORK = Path(".run/roof-creases-v9")
KINDS = ("ridge", "hip")


def surveyed_crests(triangles):
    """Require two descending faces on opposite sides, continuous heights and a visible top surface."""
    sides = defaultdict(list)
    for tri in triangles:
        for i in range(3):
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            if tuple(a[:2]) > tuple(b[:2]):
                a, b = b, a
            t = b[:2] - a[:2]
            length = np.linalg.norm(t)
            if length < 0.20:
                continue
            t = t / length
            normal = np.array([-t[1], t[0]])
            run = c[:2] - a[:2]
            across = run @ normal
            if abs(across) < 0.08:
                continue
            along_grade = (b[2] - a[2]) / length
            down = (c[2] - a[2] - (run @ t) * along_grade) / abs(across)
            if down < -0.045:
                sides[(tuple(a[:2]), tuple(b[:2]))].append(
                    (np.sign(across), np.array([a[2], b[2]]))
                )
    grouped = defaultdict(list)
    if sides:
        ends, heights = [], []
        for pair, planes in sides.items():
            z = [
                (a + b) / 2
                for sa, a in planes
                for sb, b in planes
                if sa > 0 > sb and np.max(abs(a - b)) < 0.15
            ]
            if z:
                ends.append(pair)
                heights.append(max(z, key=np.mean))
        if ends:
            pts, z = np.asarray(ends), np.asarray(heights)
            ts = np.array([0.25, 0.5, 0.75])
            loc = pts[:, :1] + (pts[:, 1:] - pts[:, :1]) * ts[None, :, None]
            actual, _ = swiss.roof_heights(loc, triangles)
            visible = np.all(abs(actual - (z[:, :1] + (z[:, 1:] - z[:, :1]) * ts)) < 0.18, axis=1)
            for pair, level in zip(pts[visible], z[visible], strict=True):
                length = np.linalg.norm(pair[1] - pair[0])
                kind = "ridge" if abs(level[1] - level[0]) / length <= 0.10 else "hip"
                grouped[kind].append(LineString(pair))
    lines = {k: [] for k in KINDS}
    features = []
    for kind, paths in grouped.items():
        merged = line_merge(union_all(paths))
        for part in getattr(merged, "geoms", (merged,)):
            xy = np.asarray(part.simplify(0.04).coords)
            for a, b in zip(xy[:-1], xy[1:], strict=True):
                if np.linalg.norm(a - b) < 1.7:
                    continue
                p = np.stack((a, b))
                lines[kind].append(p.tolist())
                # Sample just inside this crest to avoid assigning the height of a touching upper roof.
                s = np.array([0.02, 0.98])
                zs, _ = swiss.roof_heights(a + s[:, None] * (b - a), triangles)
                if np.isfinite(zs).all():
                    slope = (zs[1] - zs[0]) / 0.96
                    features.append(
                        feature(
                            kind,
                            LineString(p),
                            heights_m=[zs[0] - 0.02 * slope, zs[1] + 0.02 * slope],
                        )
                    )
    lines["apex"] = [list(shape(f["geometry"]).coords[0]) for f in apices(features)]
    return lines


def jobs(split):
    return benchmark.jobs() if split == "test" else batches(split)


def roof_cases(job):
    key, group = job
    held = group.startswith("v7-")
    if group.endswith("bern"):
        if held:
            folder = benchmark.WORK / "bern"
            spec = json.loads(benchmark.SWISS.read_bytes())["tiles"][key]
        else:
            folder, spec = bern_sets()[key]
        for ident, image, poly, g, shift, tri in registered_roofs(folder, key, spec):
            labels = surveyed_crests(tri)

            def pixels(values, g=g, shift=shift):
                arr = np.array(values, dtype=float).reshape(-1, 2)
                arr[:, 1] = 1000 - arr[:, 1]
                return arr / g - 0.5 + shift

            gt = {k: pixels(labels[k]).reshape(-1, 2, 2).tolist() for k in KINDS}
            gt["apex"] = pixels(labels["apex"]).tolist()
            yield str(ident), image, poly, g, gt, [], None
    else:
        if held:
            ids = set(json.loads(benchmark.LINZ.read_bytes())["windows"][key]["buildings"])
            job_nz = (key, "test", ids, CACHE)
        else:
            job_nz = nz_sets()[job]
        for im, poly, g, mask, off, surf, ground, _, row in linz.reference_roofs(
            job_nz, root=benchmark.WORK / "nz" if held else None
        ):
            pts, _ = extract(im, poly, g)

            def classify(x, mask=mask, off=off, g=g, surf=surf, ground=ground):
                return (
                    nz.height_labels(np.asarray(x).reshape(-1, 2, 2), mask, off, g, surf, ground)
                    if len(x)
                    else np.empty(0, int)
                )

            kinds = classify(pts)
            labels = {k: pts[kinds == n].tolist() for n, k in enumerate(KINDS, 1)}
            labels["apex"] = (
                None  # Laser transects constrain individual lines, not whole-roof summit positions.
            )
            yield str(row["building"]), im, poly, g, labels, pts[kinds >= 0].tolist(), classify


def prepare(task):
    split, job = task
    cv2.setNumThreads(1)
    out = WORK / split
    out.mkdir(parents=True, exist_ok=True)
    chips, rows = [], []
    for ident, photo, roof, g, refs, known, _ in roof_cases(job):
        chip, origin, step = roof_chip(photo, roof, g)

        def convert(values, n, origin=origin, step=step):
            return ((np.asarray(values).reshape(-1, n, 2) - origin) / step).tolist()

        record = {k: convert(refs[k], 2) for k in KINDS}
        record["apex"] = None if refs["apex"] is None else [p[0] for p in convert(refs["apex"], 1)]
        rows.append(dict(id=ident, known=convert(known, 2), gsd=g * step, **record))
        chips.append(chip)
    dest = out / ("-".join(job) + ".npz")
    tmp = dest.with_suffix(f".{os.getpid()}.npz")
    np.savez(
        tmp,
        chips=np.asarray(chips, np.uint8),
        rows=json.dumps(rows),
        area=job[0],
        country="bern" if job[1].endswith("bern") else "nz",
    )
    os.replace(tmp, dest)
    print(
        split,
        job,
        len(chips),
        [sum(len(r[k] or []) for r in rows) for k in (*KINDS, "apex")],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, [(s, j) for s in ("train", "validation") for j in jobs(s)]))

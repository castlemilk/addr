"""Match proposed changes of level to independently surveyed visible height jumps."""

import numpy as np
from shapely import line_merge, union_all
from shapely.geometry import LineString

from ..roof_terrace_steps import distinct
from .stepped_roof_samples import seam_labels


def surveyed_steps(tri, origin, g):
    paths = [LineString(p) for p, y in seam_labels(tri) if y == 2]
    if not paths:
        return np.empty((0, 2, 2))
    merged = line_merge(union_all(paths))
    lines = []
    for part in getattr(merged, "geoms", (merged,)):
        xy = np.asarray(part.simplify(0.05).coords)
        lines.extend(
            (a, b) for a, b in zip(xy[:-1], xy[1:], strict=True) if np.linalg.norm(b - a) >= 1.7
        )
    kept = []
    for p in sorted(lines, key=lambda q: -np.linalg.norm(np.subtract(*q))):
        if distinct(p, kept, 1):
            kept.append(p)
    return np.asarray(kept).reshape(-1, 2, 2) * [1 / g, -1 / g] + origin


def aligned_labels(paths, gold, g):
    if not len(gold):
        return np.zeros(len(paths), int)
    refs = [LineString(q) for q in gold]
    unit = np.asarray([np.subtract(*q) / s.length for q, s in zip(gold, refs, strict=True)])
    bands = [s.buffer(0.45 / g, cap_style="flat") for s in refs]
    result = []
    for path in paths:
        s = LineString(path)
        parallel = np.flatnonzero(abs(unit @ (np.subtract(*path) / s.length)) >= 0.974)
        result.append(
            int(
                any(
                    s.intersection(bands[i]).length >= 0.74 * s.length
                    and s.length >= 0.40 * refs[i].length
                    for i in parallel
                )
            )
        )
    return np.asarray(result)

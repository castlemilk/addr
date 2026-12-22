"""Test the registered crease detector on overlapping parts of large roofs.

A crop edge is artificial. Only measurements supported away from that boundary
are compared across windows. Predictions stay expressed on the original aerial.
"""

from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, Point, box

from .. import direct_roof_crests as core
from .. import roof_face_release as release

KINDS = (*release.trial.KINDS, "apex")


def windows(roof, g):
    lo = np.array(roof.bounds[:2])
    hi = np.array(roof.bounds[2:])
    extent = (hi - lo) * g
    if max(extent) < 10:
        return
    for scale, fraction in enumerate((0.55, 0.76)):
        width = max(8.2, max(extent) * fraction) / g
        if width > (hi - lo).max() * 0.94:
            continue
        centers = []
        for a, b in zip(lo, hi, strict=True):
            if b - a <= width:
                centers.append([(a + b) / 2])
            else:
                gap = b - a - width
                centers.append(
                    np.linspace(
                        a + width / 2, b - width / 2, 1 + int(np.ceil(gap / (width * 0.48)))
                    )
                )
        for x in centers[0]:
            for y in centers[1]:
                cut = box(x - width / 2, y - width / 2, x + width / 2, y + width / 2)
                inside = roof.intersection(cut)
                for part in getattr(inside, "geoms", (inside,)):
                    if (
                        part.geom_type != "Polygon"
                        or part.area * g * g < 20
                        or part.area < width**2 * 0.22
                    ):
                        continue
                    new_eave = cut.boundary.intersection(roof).difference(
                        roof.boundary.buffer(0.45 / g)
                    )
                    yield scale, part, new_eave


def candidates(im, roof, g, base):
    engine = core.registered(core.REGISTRATION.read_bytes())[0]
    by_kind = defaultdict(list)
    for i, (scale, poly, border) in enumerate(windows(roof, g)):
        predicted = core.candidates(im, poly, g, engine)
        for k, rows in predicted.items():
            for r in rows[:12]:
                p = np.asarray(r["point"] if k == "apex" else r["points"])
                geom = Point(p) if p.ndim == 1 else LineString(p)
                if not border.is_empty and border.distance(geom) * g < 0.80:
                    continue
                by_kind[k].append((p, r["score"], i, scale))
    out = {k: [] for k in KINDS}
    axes = np.asarray([r["points"] for r in base["lines"]]).reshape(-1, 2, 2)
    tops = np.asarray([r["point"] for r in base["apexes"]]).reshape(-1, 2)
    for k, rows in by_kind.items():
        seen = set()
        for i in sorted(range(len(rows)), key=lambda j: -rows[j][1]):
            if i in seen:
                continue
            p, _, _, _ = rows[i]
            cloud = np.array([r[0] for r in rows])
            if k == "apex":
                near = np.linalg.norm(cloud - p, axis=1) * g <= 0.48
            else:
                angle, sep, overlap = release.trial.distances(p, cloud, g)
                length = np.linalg.norm(cloud[:, 1] - cloud[:, 0], axis=1)
                ratio = length / np.linalg.norm(p[1] - p[0])
                near = (
                    (angle >= 0.974)
                    & (sep <= 0.47)
                    & (overlap >= 0.55)
                    & (ratio >= 0.51)
                    & (ratio <= 1.96)
                )
            idx = np.flatnonzero(near)
            seen.update(idx.tolist())
            if not len(idx):
                continue
            # Repeated views can provide independent pixel positions within a crop,
            # but share the same photograph. Each window has one vote.
            votes = {}
            for j in idx:
                q, s, pos, scale = rows[j]
                if pos not in votes or s > votes[pos][1]:
                    votes[pos] = (q, s, scale)
            pts, scores, scales = zip(*votes.values(), strict=True)
            coords = np.array(pts)
            if k != "apex":
                flip = (coords[:, 1] - coords[:, 0]) @ (p[1] - p[0]) < 0
                coords[flip] = coords[flip, ::-1]
            p = np.average(coords, axis=0, weights=np.asarray(scores) ** 2 + 0.02)
            if k == "apex":
                if len(tops) and np.linalg.norm(tops - p, axis=1).min() * g < 0.60:
                    continue
            elif release.coincide(p, axes, g):
                continue
            feat = [
                max(scores),
                np.mean(scores),
                len(votes),
                len(set(scales)),
                np.sqrt(roof.area) * g,
            ]
            if k != "apex":
                feat.append(np.linalg.norm(p[1] - p[0]) * g)
            out[k].append(dict(geometry=p.tolist(), x=np.round(feat, 6).tolist()))
    return out

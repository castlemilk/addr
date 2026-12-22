"""Supervised, development-only curriculum of known attached sections.

Use well-placed seed rectangles to teach direction independently of the
upstream classifier. Their selection uses the survey, so never evaluate
end-to-end performance with these inputs.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, area, from_wkt, intersection, polygons

from .. import roof_oblique_eaves as edges
from .collect_oblique_eaves import DEV
from .reserve_oblique_roofs import CACHE, digest, write
from .train_lower_returns import ORIGINS, SOURCES, prev, raster, read


def generate(g):
    if g not in DEV:
        raise ValueError("Training only")
    src = read(SOURCES)["tiles"]
    for t, sums, *_ in prev.manifest(g):
        if "path" not in src[t]:
            continue
        h = raster(src[t])
        loc = read(ORIGINS / (t + ".json"))
        rows, _, _ = prev.inputs(t, sums)
        for r, truth in zip(rows, prev.labels(t, sums), strict=True):
            uid = r["uid"]
            if uid != truth["uid"]:
                raise ValueError("Changed reference")
            if truth["kind"] != "level" or not r["q"] or uid not in loc or loc[uid]["fit"] < 0.95:
                continue
            p = from_wkt(r["p"])
            target = from_wkt(truth["reference"]).difference(p)
            parts = polygons(r["q"])
            hit = area(intersection(parts, target))
            scores = hit / (area(parts) + target.area - hit)
            j = int(scores.argmax())
            if scores[j] < 0.26:
                continue
            rgb = cv2.imread(str(prev.WORK / "chips" / (uid + ".png")))[:, :, ::-1].copy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                raise ValueError("Changed photo")
            items = edges.observe(
                p,
                r["edges"][j],
                r["q"][j],
                rgb,
                0.125,
                surface=h,
                neighbours=[],
                origin=np.array(loc[uid]["lo"]) * 0.125,
            )
            if not items:
                continue
            y = []
            for a in items:
                q = Polygon(a["ring"])
                hit = q.intersection(target).area
                y.append(hit / (q.area + target.area - hit))
            yield dict(uid=uid, tile=t, obs=items, y=y)


def versions():
    return [digest(Path(__file__)), digest(Path(edges.__file__)), digest(prev.WORK / "plan.json")]


def extra(g):
    if g not in DEV:
        raise ValueError("Training only")
    d = read(CACHE / (g + "-extra.json"))
    if d["versions"] != versions():
        raise ValueError("Regenerate examples")
    return d["rows"]


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for g in DEV:
        examples = list(generate(g))
        print(g, len(examples))
        write(CACHE / (g + "-extra.json"), dict(versions=versions(), rows=examples))

"""Replay real marked right-angle junctions as positive geometry controls for the crossing check."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from .. import ridge_crossings as model
from ..experiments.roof_benchmark.roof_graph_review import junctions
from ..scene_training import atomic_json
from . import train_line_continuity as previous
from .continuity_cases import cases
from .evaluate_roof_crests import read
from .fit_ridge_crossings import REPORT
from .prepare_direct_valleys import digest


def incident_rays(node, lines, g):
    pos = np.array(node["point"])
    rays = []
    for key in node["foldIds"]:
        p = np.array(lines[key]["points"])
        u, length = model.parent.unit(p)
        at = np.clip((pos - p[0]) @ u, 0, length)
        for distance, axis in ((at, -u), (length - at, u)):
            if distance * g > 0.12 and not any(axis @ v > 0.975 for v in rays):
                rays.append(axis)
    return rays


def region(job):
    import cv2

    cv2.setNumThreads(1)
    parent = model.parent.REGISTRATION.read_bytes()
    card = model.registered(model.REGISTRATION.read_bytes(), parent)
    _, w = model.parent.registered(parent)
    out = Counter()
    for _, photo, roof, g, refs, _ in cases(job):
        out["roofs"] += 1
        rows = [
            dict(id=f"{k}-{i}", kind=k, points=p)
            for k in model.parent.KINDS
            for i, p in enumerate(refs[k])
        ]
        by_id = {r["id"]: r for r in rows}
        known = []
        for node in junctions(rows, g):
            rays = incident_rays(node, by_id, g)
            # A true T has an opposing pair and a transverse third arm; a Y can also have three arms.
            angles = [u @ v for u, v in combinations(rays, 2)]
            if not any(abs(v) <= np.sin(np.deg2rad(15)) for v in angles):
                continue
            is_t = len(rays) == 3 and min(angles) < -np.cos(np.deg2rad(20))
            known.append((node, is_t))
        if not known:
            continue
        out["roofsWithRightAngles"] += 1
        layer = dict(lines=rows, apexes=[])
        pairs = list(model.crossing_candidates(layer, g))
        kept = (
            layer
            if not pairs
            else model.apply_layer(model.Aerial(photo, roof, g), layer, w, card, pairs)
        )
        surviving = {r["id"] for r in kept["lines"]}
        for node, is_t in known:
            preserved = all(key in surviving for key in node["foldIds"])
            out["rightAngleJunctions"] += 1
            out["preservedRightAngleJunctions"] += int(preserved)
            if is_t:
                out["tJunctions"] += 1
                out["preservedTs"] += int(preserved)
    return out


def main():
    sets = {
        k: [j for j in read(previous.REPORT / (k + ".json"))["areas"] if j[1].endswith("bern")]
        for k in ("regression", "additional")
    }
    with ProcessPoolExecutor(5) as pool:
        result = {k: dict(sum(pool.map(region, areas), Counter())) for k, areas in sets.items()}
    atomic_json(
        REPORT / "surveyed-junctions.json", dict(registration=digest(model.REGISTRATION), **result)
    )
    print(result)


if __name__ == "__main__":
    main()

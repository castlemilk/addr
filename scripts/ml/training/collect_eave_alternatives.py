"""Weak supervision from a separate development set. Never use blind photo reads."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt
from shapely.affinity import translate

from .. import roof_eave_alternatives as choose
from .prepare_eave_alternatives import CACHE, OUT, base, digest, parent, read, verify_parent
from .train_eave_evidence import G, jobs, locate

SEED = 20261215


@lru_cache(maxsize=1)
def resources():
    cv2.setNumThreads(1)
    return read(parent.FIRST / "fit.json"), base.weights()


def variants(p, seed):
    yield "clean", p
    box = choose.edges.frame(p, G, (10000, 10000))
    for idx, m in enumerate((0.30, 0.45, 0.60, 1.0)):
        for sign in (-1, 1):
            yield (
                "small" if m < 0.9 else "one",
                choose.edges.slide(box, G, (seed + idx) % 4, sign * m),
            )
    yield (
        "shift",
        translate(p, *((np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])[seed % 4]) * 1.5 / G)),
    )


def discrepancy(p, truth):
    return round(p.hausdorff_distance(truth) * G, 5)


def example(p, rgb, z, truth, pack, uid, kind, side_id):
    # Simulated geometry tests omit neighbouring records in both arms.
    actions = parent.route(p, rgb, G, [], base.run(p, rgb, G, z, [], pack))

    def error(action):
        return discrepancy(Polygon(action["proposal"]) if action["proposal"] else p, truth)

    candidates = []
    for item in choose.options(p, rgb, G, [], actions):
        quality = error(item)
        item.pop("proposal")
        candidates.append(dict(**item, error=quality))
    prev = actions["review"]
    return dict(
        uid=uid,
        kind=kind,
        index=side_id,
        start=discrepancy(p, truth),
        prior=error(actions["parent"]),
        trial=error(prev),
        status=prev["status"],
        candidates=candidates,
    )


def collect(job):
    info, pack = resources()
    group, tile = job[:2]
    keep = {r["uid"]: r["sha"] for r in info[group] if r["tile"] == tile}
    if not keep:
        return []
    rows, origin, folder = locate(job)
    height = base.audit.frozen.data.raster(job[-1])
    result = []
    for r in rows:
        uid = r["uid"]
        if uid not in keep:
            continue
        sha = keep.pop(uid)
        rgb = base.photo(folder / (uid + ".png"), sha)
        truth = from_wkt(r["p"])
        z = base.wall.grid(rgb, G, height, np.asarray(origin[uid]) * G, 0.5)
        seed = int(sha[:8], 16)
        for idx, (kind, p) in enumerate(variants(truth, seed)):
            if choose.edges.frame(p, G, rgb.shape) is None:
                continue
            result.append(
                example(p, rgb, z if (seed + idx) % 3 else None, truth, pack, uid, kind, idx)
            )
    if keep:
        raise ValueError("Missing development image")
    return result


def signature():
    return [
        digest(Path(__file__)),
        digest(Path(choose.__file__)),
        digest(OUT / "allocation.json"),
        digest(parent.FIRST / "locked.json"),
    ]


def main():
    import json

    verify_parent()
    if (OUT / "locked.json").exists():
        raise ValueError("Locked")
    info, _ = resources()
    work = [
        j for g in ("fit", "validation") for j in jobs(g) if j[1] in {r["tile"] for r in info[g]}
    ]
    with ProcessPoolExecutor(4) as pool:
        for j, rows in zip(work, pool.map(collect, work), strict=True):
            file = CACHE / (j[0] + "-" + j[1] + ".json")
            data = dict(inputs=signature(), rows=rows)
            content = json.dumps(
                data, separators=(",", ":"), default=lambda v: v.tolist(), allow_nan=False
            )
            if file.exists() and file.read_text() != content:
                raise ValueError("Stale cache, use new path")
            file.write_text(content)
            print(j[:2], len(rows), flush=True)


if __name__ == "__main__":
    main()

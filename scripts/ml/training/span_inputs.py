"""Read only registered image inputs, never derive a proposal from an answer or paired trial."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
from shapely import from_wkt

from .. import roof_surface_edges as parent
from .collect_wall_sections import locate
from .reserve_cover_spans import CACHE, NAME, REPLAY, data, jobs, old, read, write

G = data.G


def inputs(j):
    src, near, folder = data.inputs(j)
    if j[0] == NAME:
        _, offsets, _ = locate(j)
        origins = [(offsets[a["uid"]] * G).tolist() for a in src]
    else:
        records = data.collected(j)
        if any(a["uid"] != r["uid"] for a, r in zip(src, records, strict=True)):
            raise ValueError("Wrong offset")
        origins = [r.get("origin") for r in records]
    h = data.raster(j[-1]) if "path" in j[-1] else None
    for a, origin in zip(src, origins, strict=True):
        if origin is None and j[0] == "fit":
            yield a, from_wkt(a["p"]), None, {}
            continue
        photo = old.baseline.photo(a, folder)
        yield (
            a,
            from_wkt(a["p"]),
            photo,
            dict(
                origin=origin or (0, 0),
                surface=h if origin is not None else None,
                neighbours=near[a["uid"]],
            ),
        )


@cache
def load():
    cv2.setNumThreads(1)
    return parent.load()


def file(j):
    return CACHE / ("parent-" + j[1] + ".json")


def baseline(j):
    path = file(j)
    if path.exists():
        return len(prior(j))
    if j[0] == REPLAY:
        rows = old.train.prior(j)
    else:
        rows = []
        for _a, p, rgb, kw in inputs(j):
            out = parent.propose(p, rgb, G, load(), **kw)
            rows.append(
                {
                    k: out[k]
                    for k in (
                        "accepted",
                        "footprintReview",
                        "sectionReview",
                        "wallReview",
                        "separateCovers",
                    )
                    if out and k in out
                }
            )
    write(path, dict(source=[j[0], j[2][1], j[-1].get("sha256")], rows=rows))
    print(j[:2], len(rows), flush=True)
    return len(rows)


def prior(j):
    d = read(file(j))
    if d["source"] != [j[0], j[2][1], j[-1].get("sha256")]:
        raise ValueError("Wrong cached parent")
    return d["rows"]


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        for g in sys.argv[1:]:
            print(g, sum(pool.map(baseline, jobs(g))))

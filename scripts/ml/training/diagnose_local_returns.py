"""After the locked comparison, size a local search. No selection or fitting on these answers."""

import numpy as np
import shapely

from . import result_local_returns as scored
from .reserve_local_returns import OUT, digest, read, save

TARGET = OUT / "reach.json"


def neighbours(p, g):
    """Proposals depend only on the earlier polygon. No fitted model or image yet."""
    a = shapely.get_coordinates(p.exterior)[:-1]
    if p.interiors:
        return
    n = len(a)
    extent = np.arange(-3.2, 3.21, 0.1) / g
    extent = extent[abs(extent) > 0.05 / g]
    for i in range(n):
        j = (i + 1) % n
        edge = a[j] - a[i]
        if np.linalg.norm(edge) * g < 0.45:
            continue
        normal = edge[::-1] * [1, -1] / np.linalg.norm(edge)
        # Keep the opposite side and its two corners unchanged.
        for tag, indices in [("edge", [i, j]), ("one end", [i]), ("one end", [j])]:
            z = np.repeat(a[None], len(extent), axis=0)
            z[:, indices] += extent[:, None, None] * normal
            yield tag, shapely.polygons(z)
        # Straighten one segment or remove one small detour.
        if n > 4:
            yield "simplify", shapely.polygons(np.delete(a, [i], axis=0)[None])
            if n > 5:
                yield "simplify", shapely.polygons(np.delete(a, [i, j], axis=0)[None])


def reachable(p, g, target):
    results = {}
    for k, array in neighbours(p, g):
        valid = shapely.is_valid(array)
        z = array[valid]
        if not len(z):
            continue
        values = shapely.hausdorff_distance(z, target) * g
        hit = np.flatnonzero(values <= 0.35005)
        if not len(hit):
            continue
        for j in hit:
            m = scored.grade.run.judge.measure(p, z[j], target, g)
            if m["maxM"] > 0.35 or m["falseAdd"] or m["falseCut"]:
                continue
            if scored.grade.run.corners.loss(p, z[j], target, g)["lost"]:
                continue
            if k not in results or results[k] > m["maxM"]:
                results[k] = m["maxM"]
    return results


def main():
    info = read(scored.REPORT)
    if digest(scored.DETAIL) != info["files"][str(scored.DETAIL)]:
        raise ValueError("Scores changed")
    pred = {r["code"]: r for r in read(scored.frozen.PRED)["local"]}
    records = []
    for s in read(scored.DETAIL)["edited"]:
        if s["values"]["after"]["maxM"] <= 0.35:
            continue
        r = pred[s["code"]]
        p = shapely.Polygon(*r["shapes"]["after"])
        y = shapely.Polygon(*s["truth"])
        g = r["g"]
        best = reachable(p, g, y)
        close = p.exterior.intersection(y.boundary.buffer(0.02 / g)).length / p.exterior.length
        records.append(
            dict(number=s["number"], withinTwoCm=close, passing=best, reason=s["status"])
        )
    print(
        "diagnostic only",
        len(records),
        "possible",
        [(x["number"], list(x["passing"])) for x in records if x["passing"]],
    )
    print("at least half the boundary within 2cm", sum(x["withinTwoCm"] >= 0.5 for x in records))
    save(TARGET, dict(referenceAssisted=True, records=records, source=digest(scored.REPORT)))


if __name__ == "__main__":
    main()

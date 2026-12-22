"""Shared survey geometry. Keep the grader independent of model and training imports."""

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


def surface(mesh, origin, g):
    # Separate roof levels only after inference. Two triangles must share a
    # full 3D edge. A common XY location or a touching point is insufficient.
    def edges(triangle):
        a, b, c = map(tuple, triangle)
        return {frozenset(pair) for pair in ((a, b), (b, c), (c, a))}

    pending = {i: edges(t) for i, t in enumerate(mesh)}
    levels = []
    while pending:
        k, connected = pending.popitem()
        group = [k]
        while touching := [i for i, e in pending.items() if e & connected]:
            for idx in touching:
                connected.update(pending.pop(idx))
                group.append(idx)
        points = {p for edge in connected for p in edge}
        polygon = unary_union(
            [Polygon(np.asarray(mesh[i])[:, :2] * [1 / g, -1 / g] + origin) for i in group]
        )
        levels.append((max(v[2] for v in points), min(v[2] for v in points), polygon))
    return sorted(levels, key=lambda x: (x[0], x[2].area), reverse=True)

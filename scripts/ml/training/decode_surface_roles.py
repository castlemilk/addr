"""Construct separate surfaces, then allow at most one supported footprint extension.

The type estimate is deliberately unable to authorise a join. All outlined holes
and competing map targets survive. No snapping across a detected physical gap.
"""

import cv2
import numpy as np
from shapely import Polygon, get_parts
from shapely.affinity import translate
from shapely.ops import unary_union

from .data_level_contours import dump
from .offer_run_offsets import safety


def panel(b, p, g):
    """Fit four sides measured in the local eave frame. Only grow from a real shared run."""
    points = np.asarray(b.exterior.coords)
    rectangle = cv2.minAreaRect(points.astype("f"))
    v = cv2.boxPoints(rectangle).astype(float)
    longest = np.diff(v, axis=0)[0]
    unit = longest / np.linalg.norm(longest)
    start = np.asarray(p.exterior.coords)
    dv = np.diff(start, axis=0)
    length = np.linalg.norm(dv, axis=-1)
    cands = []
    for x, t, d in zip(start[:-1], dv, length, strict=True):
        if d * g < 1.1:
            continue
        u = t / d
        if min(abs(u @ unit), abs(u @ np.array([-unit[1], unit[0]]))) > np.sin(np.deg2rad(10)):
            continue
        n = np.array([-u[1], u[0]])
        if n @ (np.array(b.centroid.coords[0]) - x) < 0:
            n = -n
        proj = (points - x) @ u
        ortho = (points - x) @ n
        lo, hi = proj.min(), proj.max()
        if abs(lo) * g < 0.26:
            lo = 0.0
        if abs(hi - d) * g < 0.26:
            hi = d
        depth = ortho.max()
        if depth * g < 0.65 or ortho.min() * g > 0.24:
            continue
        run = max(0, min(hi, d) - max(0, lo))
        if run * g < 1.18 or run < 0.52 * (hi - lo):
            continue
        a1, a2 = x + lo * u, x + hi * u
        panel = Polygon([a1 - 0.1 * n / g, a2 - 0.1 * n / g, a2 + depth * n, a1 + depth * n])
        # The inside lip unites coincident edges without an exterior buffer.
        q = p | panel
        if q.geom_type != "Polygon" or len(q.interiors) != len(p.interiors):
            continue
        added = q - p
        if added.area * g * g < 1.9 or added.area > 0.56 * p.area:
            continue
        supported = (added & b).area / added.area
        capture = (b & q).area / b.area
        if supported < 0.71 or capture < 0.91:
            continue
        cands.append((supported + capture + 0.1 * run / (hi - lo), q, run * g, supported))
    if cands:
        _, q, run, support = max(cands, key=lambda t: t[0])
        return q, dict(runM=round(float(run), 3), support=round(float(support), 3))
    return None, {}


def surface_label(u, anchor, threshold):
    prob = u["membership"]
    f = u["feature"]
    if anchor:
        return "main" if prob["main"] >= 0.5 else "target"
    if prob["separate"] >= 0.5 or f["gap"] > 0.48:
        return "separate"
    if prob["main"] > 0.62 and f["inside"] > 0.5:
        return "main"
    if prob["attached"] >= (0.5 if f["inside"] >= 0.5 else threshold) and (
        f["inside"] >= 0.5
        or (u["source"] != "context" and f["gap"] <= 0.14 and f["contact"] >= 1.8)
    ):
        return "attached"
    return "uncertain"


def interpret(u, anchor, threshold):
    kind = surface_label(u, anchor, threshold)
    score = u["appearance"]
    use = max(score, key=score.get)
    return dict(
        shape=u["shape"],
        source=u["source"],
        affiliation=kind,
        use=use if kind in {"attached", "uncertain"} and score[use] >= 0.38 else None,
        typeScores={k: round(x, 4) for k, x in score.items()} if not anchor else None,
        scores={k: round(x, 4) for k, x in u["membership"].items()},
        area=round(u["feature"]["area"], 2),
        inside=round(u["feature"]["inside"], 3),
    )


def isolated(p, layers, g):
    # Make an exact partition of the requested footprint, including any residual
    # unassigned body. Nearby masks cannot claim a piece of that footprint.
    remaining = p
    parts = []
    for i in sorted(range(1, len(layers)), key=lambda i: -layers[i]["scores"]["attached"]):
        layer = layers[i]
        if layer["affiliation"] != "attached":
            continue
        candidate = Polygon(*layer["shape"])
        shared = remaining & candidate
        if shared.area < 0.48 * candidate.area:
            continue
        for part in get_parts(shared):
            if part.geom_type != "Polygon" or part.area * g * g < 2:
                continue
            parts.append(dict(index=i, shape=dump(part), role="attached", use=layer["use"]))
            remaining = remaining - part
    for part in get_parts(remaining):
        if part.geom_type == "Polygon" and not part.is_empty:
            parts.append(
                dict(
                    index=0 if layers else None,
                    shape=dump(part),
                    role="body" if layers else "unknown",
                )
            )
    polygons = [Polygon(*v["shape"]) for v in parts]
    if (unary_union(polygons) ^ p).area * g * g > 0.001 or abs(
        sum(z.area for z in polygons) - p.area
    ) * g * g > 0.001:
        raise ValueError("Partition lost area")
    return parts


def shift(row):
    return np.asarray(row["alignment"]["shiftM"]) / row["g"]


def decode(row, neighbours, threshold):
    g = row["g"]
    p = Polygon(*row["start"])
    delta = shift(row)
    opts = row["regions"]
    layers = [interpret(u, j == 0, threshold) for j, u in enumerate(opts)]
    proposals = []
    for i, u in enumerate(opts[1:], 1):
        f = u["feature"]
        if (
            f["inside"] > 0.94
            or u["membership"]["attached"] < 0.38
            or f["area"] < 3
            or f["gap"] > 0.32
        ):
            continue
        b = translate(Polygon(*u["shape"]), *(-delta))
        q, stats = panel(b, p, g)
        if q is None:
            continue
        veto = safety(p, q, g, neighbours)
        if not veto and (
            layers[i]["affiliation"] != "attached" or u["membership"]["attached"] < threshold
        ):
            veto = "uncertain join"
        if not veto and (u["source"] == "context" or f["gap"] > 0.14 or f["contact"] < 1.8):
            veto = "no continuous seam"
        if not veto and (row["alignment"]["stabilityM"] > 0.25 or f["support"] < 0.42):
            veto = "registration"
        if not veto and any(
            layer["affiliation"] == "separate"
            and ((translate(q - p, *delta) & Polygon(*layer["shape"])).area * g * g > 0.35)
            for layer in layers
        ):
            veto = "competing roof"
        proposals.append(dict(region=i, shape=dump(q), veto=veto, **stats))
    proposals.sort(key=lambda a: -layers[a["region"]]["scores"]["attached"])
    top = proposals[0] if proposals else None
    selected = top and not top["veto"]
    return dict(
        layers=layers,
        alignment=row["alignment"],
        proposals=proposals,
        reason=("supported" if selected else top["veto"] if top else "keep footprint"),
        picks={"final": 0 if selected else None},
        attempt=top["shape"] if top else row["start"],
        final=top["shape"] if selected else row["start"],
    )


def finish_parts(z, g):
    offset = np.asarray(z["alignment"]["shiftM"]) / g
    p = translate(Polygon(*z["final"]), *offset)
    z["surfaces"] = isolated(p, z["layers"], g)

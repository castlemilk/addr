"""Find a single full gable crest using evidence from both end walls and both pitched faces."""

import numpy as np
from shapely.geometry import LineString
from shapely.ops import split

from .measured_valley_branches import sample
from .roof_fold_evidence import evaluate_head
from .roof_segment_model import face_data


def proposals(obs, fold):
    roof, g = obs.roof, obs.g
    if roof.interiors or not 17 < roof.area * g * g < 730:
        return None
    rect = np.asarray(roof.minimum_rotated_rectangle.exterior.coords[:4])
    a = np.roll(rect, -1, axis=0) - rect
    dims = np.linalg.norm(a[:2], axis=1)
    if min(dims) * g < 2.2 or roof.area / (dims[0] * dims[1]) < 0.90:
        return None
    center = rect.mean(0)
    paths = []
    layout = []
    for i in range(2):
        span = dims[i]
        width = dims[1 - i]
        if span * g < 3.2 or span / width < 0.67:
            continue
        u = a[i] / span
        n = u[::-1] * [-1, 1]
        for offset in (-0.24, -0.16, -0.08, 0, 0.08, 0.16, 0.24):
            for tilt in (-0.065, 0.0, 0.065):
                axis = u + tilt * n
                mid = center + offset * width * n
                ray = LineString([mid - 1.5 * span * axis, mid + 1.5 * span * axis])
                p = roof.intersection(ray)
                if p.geom_type != "LineString" or p.length < 0.86 * span:
                    continue
                xy = np.array([p.coords[0], p.coords[-1]])
                paths.append(xy)
                layout.append(
                    [
                        span * g,
                        width * g,
                        span / width,
                        abs(offset),
                        abs(tilt),
                        roof.area / (dims[0] * dims[1]),
                    ]
                )
    if not paths:
        return None
    p = np.array(paths)
    layout = np.array(layout)
    x = obs.matrix(p)
    start = p[:, 0]
    v = p[:, 1] - start
    frac = np.array([[0.02, 0.32], [0.34, 0.66], [0.68, 0.98]])
    subs = start[:, None, None, :] + v[:, None, None, :] * frac[None, :, :, None]
    h = evaluate_head(obs.matrix(subs.reshape(-1, 2, 2)), fold).reshape(len(p), 3, 4)
    u = v / np.linalg.norm(v, axis=1)[:, None]
    n = u[:, ::-1] * [-1, 1]
    control = (
        p[:, None, :, :] + n[:, None, None, :] * np.array([-0.76, 0.76])[None, :, None, None] / g
    )
    nearby = evaluate_head(obs.matrix(control.reshape(-1, 2, 2)), fold).reshape(len(p), 2, 4)
    s = evaluate_head(x, fold)
    extra = [
        layout,
        x,
        s,
        h[:, :, 0].min(1)[:, None],
        h[:, :, 0].mean(1)[:, None],
        h[:, :, 3].min(1)[:, None],
        np.sort(h[:, :, 0], axis=1),
        s[:, 0, None] - nearby[:, :, 0].max(1)[:, None],
    ]
    profile = obs.profile
    if profile.height is not None:
        stations = start[:, None, :] + v[:, None, :] * np.linspace(0.15, 0.85, 9)[None, :, None]
        norm = (
            n[:, None, None, :]
            * layout[:, 1, None, None, None]
            * np.array([-0.35, -0.20, 0, 0.20, 0.35])[None, None, :, None]
        )
        z = sample(
            profile.height,
            ((stations - profile.ref) * g)[:, :, None, :] / profile.cell + norm / profile.cell,
        )
        drop = z[:, :, 2, None] - z[:, :, [0, 1, 3, 4]]
        extra.extend([drop.mean(1), np.quantile(drop, 0.25, axis=1), (drop > 0.3).mean(1)])
    return p, np.column_stack(extra)


def draw(graph, roof, g, path):
    a, b = path
    axis = (b - a) / np.linalg.norm(b - a)
    pieces = list(split(roof, LineString([a - axis * 0.12 / g, b + axis * 0.12 / g])).geoms)
    if len(pieces) != 2 or min(q.area for q in pieces) < 0.10 * roof.area:
        return graph
    edge = pieces[0].boundary.intersection(pieces[1].boundary)
    if edge.geom_type != "LineString" or edge.hausdorff_distance(LineString(path)) * g > 0.015:
        return graph
    ps = np.asarray([edge.coords[0], edge.coords[-1]]).round(6).tolist()
    faces = [face_data(p, i, g) for i, p in enumerate(pieces)]
    return {
        **graph,
        "lines": [
            dict(
                id="gable-crest",
                kind="ridge",
                points=ps,
                faces=[f["id"] for f in faces],
                source="aerial gable crest",
            )
        ],
        "roofFaces": faces,
        "apexes": [dict(id=f"gable-apex-{i + 1}", point=p, score=1.0) for i, p in enumerate(ps)],
        "visibleSeams": [],
        "jointLayout": "image_fitted_gable",
    }


def offer(obs, graph, fold, head):
    if graph["lines"] or len(graph["roofFaces"]) != 1:
        return None
    data = proposals(obs, fold)
    if data is None:
        return None
    paths, x = data
    scores = evaluate_head(x, head).ravel()
    i = int(np.argmax(scores))
    return float(scores[i]), paths[i]

"""Recover photographed, untyped seams on an existing face mesh using a second, fitted layout."""

import numpy as np
from shapely.geometry import LineString, Polygon

from .roof_hipped_surface import KINDS, Observation
from .roof_segment_model import fold_spans


def proposals(im, roof, g, base, surface, trial, proximity):
    if trial is None or len(base["roofFaces"]) < 2:
        return []
    layout, xy, graph, _, _, slope = trial
    roles = np.array([KINDS.index(q["kind"]) for q in graph["lines"]])
    reference = xy[layout.edges]
    length = np.linalg.norm(reference[:, 1] - reference[:, 0], axis=1) * g
    unit = (reference[:, 1] - reference[:, 0]) / (length / g)[:, None]
    native = np.array([q["points"] for q in base["lines"]]).reshape(-1, 2, 2)
    old_roles = np.array([q["kind"] for q in base["lines"]], dtype=str)
    cells = [Polygon(f["ring"], f["holes"]) for f in base["roofFaces"]]
    ids = [f["id"] for f in base["roofFaces"]]
    options, known = [], []
    observation = None
    for i, j, p in fold_spans(cells, g):
        delta = p[1] - p[0]
        span = np.linalg.norm(delta) * g
        if span < 1.0 or proximity(p[None], native, g)[0] > 0.30:
            continue
        direction = delta / (span / g)
        cos = abs(unit @ direction)
        residuals = (
            np.minimum(
                np.linalg.norm(reference - p, axis=2).max(axis=1),
                np.linalg.norm(reference - p[::-1], axis=2).max(axis=1),
            )
            * g
        )
        ok = (
            (cos >= 0.95)
            & (residuals <= 0.95)
            & (np.minimum(length, span) >= 0.65 * np.maximum(length, span))
        )
        if not ok.any() or len(set(roles[ok])) != 1:
            continue
        if known and proximity(p[None], known, g)[0] >= 0.5:
            continue
        k = int(np.argmin(np.where(ok, residuals, np.inf)))
        role = KINDS[roles[k]]
        if observation is None:
            observation = Observation(im, roof, g, surface)
        rgb, z = observation.features(*p)
        if rgb[0] < 0.28 or rgb[2] < 0.25:
            continue
        normal = direction[::-1] * [-1, 1]
        flanks = [observation.features(*(p + side * normal / g))[0][0] for side in (-0.90, 0.90)]
        optical = [*rgb, rgb[0] - np.mean(flanks)]
        # Check whether rays the independently fitted layout expects at this junction
        # already exist in the original drawing with their predicted physical role.
        peers = np.any(np.isin(layout.edges, layout.edges[k]), axis=1)
        peers[k] = False
        votes = []
        for kind in KINDS:
            partners = reference[peers & (roles == KINDS.index(kind))]
            coverage = proximity(partners, native[old_roles == kind], g)
            votes.append(float(max(coverage, default=0.0)))
        source = (
            "signed faces and aerial"
            if z is None
            else "signed faces, aerial and registered heights"
        )
        shape = [
            np.log1p(span),
            cos[k],
            residuals[k],
            *votes,
            float(peers.sum()),
            len(cells),
            len(layout.rings),
        ]
        features = np.r_[
            np.eye(3)[roles[k]],
            optical,
            shape,
            z if z is not None else np.zeros(6),
            0.0 if slope is None else slope,
        ]
        q = dict(
            id=f"supported-{i + 1}-{j + 1}-{len(options) + 1}",
            kind=role,
            faces=[ids[i], ids[j]],
            points=p.round(6).tolist(),
            source=source,
        )
        options.append((q, features))
        known.append(p)
    return options


def extend(graph, selected, g):
    if not selected:
        return graph
    paths = [LineString(q["points"]) for q in selected]
    seams = [
        s
        for s in graph.get("visibleSeams", [])
        if not any(p.hausdorff_distance(LineString(s["points"])) * g < 0.05 for p in paths)
    ]
    return {
        **graph,
        "lines": [*graph["lines"], *selected],
        "visibleSeams": seams,
        "faceAudit": {**graph.get("faceAudit", {}), "uncertainBoundaries": len(seams)},
        "completedFaceEdges": [q["id"] for q in selected],
    }

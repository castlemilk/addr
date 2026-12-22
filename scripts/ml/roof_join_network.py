"""Recover photographed folds as supported shared edges of a complete roof subdivision."""

import json
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize

from . import measured_valley_branches as measured
from . import missing_valley_release as aerial
from . import roof_plane_network as plane
from .roof_segment_model import face_data, fold_spans

VERSION = "supported-roof-joins-v38.1"
CARD = plane.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
KINDS = ("ridge", "hip", "valley")
DIGEST = aerial.edge.digest


def rails(p, q, g):
    v = p[1] - p[0]
    length = np.linalg.norm(v)
    u = v / max(length, 1e-8)
    d = q[1] - q[0]
    size = np.linalg.norm(d)
    angle = abs(d @ u) / max(1e-8, size)
    t = (q - p[0]) @ u
    share = max(0, min(length, t.max()) - max(0, t.min()))
    dist = abs((q.mean(0) - p.mean(0)) @ [-u[1], u[0]]) * g
    return angle, share / max(1e-8, length), share / max(1e-8, size), dist


def evidence_lines(graph, g):
    raw = [
        (p["kind"], np.asarray(p["points"], dtype=float), float(p.get("score", 0.5)))
        for p in graph["lines"]
    ]
    raw.sort(key=lambda r: -np.linalg.norm(r[1][1] - r[1][0]) * np.clip(r[2], 0.28, 1.0))
    kept = []
    for kind, p, confidence in raw:
        line = LineString(p)
        if line.length * g < 0.6:
            continue
        for other, q, _ in kept:
            a, s, t, d = rails(p, q, g)
            if a > 0.987 and max(s, t) > 0.64 and d < 0.85:
                if d < 0.2 or kind == other and not intervening_crest(p, q, raw, g):
                    break
            # A supported hip may end at a ridge. Two full strokes crossing in
            # their interiors would need an independently observed roof junction.
            meet = line.intersection(LineString(q))
            if meet.geom_type == "Point" and not meet.is_empty:
                near = min(np.linalg.norm(np.array(meet.coords[0]) - v) for v in (*p, *q)) * g
                if near > 0.8:
                    break
        else:
            kept.append((kind, p, confidence))
    return kept


def intervening_crest(p, q, rows, g):
    middle = (p.mean(0) + q.mean(0)) / 2
    u = p[1] - p[0]
    n = np.array([-u[1], u[0]]) / max(1e-8, np.linalg.norm(u))
    gap = abs((q.mean(0) - p.mean(0)) @ n)
    return any(
        kind == "ridge"
        and rails(p, r, g)[0] > 0.96
        and rails(p, r, g)[1] > 0.4
        and abs((r.mean(0) - middle) @ n) < gap * 0.4
        for kind, r, _ in rows
    )


def anchored_segments(roof, base, scaffold, g, reach):
    axes = []
    for _, p, _ in base:
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        u = v / length
        limit = min(reach / g, 0.52 * length + 0.45 / g)
        axes.append(LineString((p[0] - u * limit, p[1] + u * limit)))
    result = []
    for i, (_, p, _) in enumerate(base):
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        u = v / length
        points = []
        for geometry in [scaffold, *axes[:i], *axes[i + 1 :]]:
            inter = axes[i].intersection(geometry)
            points.extend(shapely.get_coordinates(inter))
        if not points:
            result.append(LineString(p))
            continue
        t = (np.asarray(points) - p[0]) @ u
        for_end = t[t <= 0.18 / g]
        for_start = t[t >= length - 0.18 / g]
        lo = float(for_end[np.argmin(abs(for_end))]) - 0.001 / g if len(for_end) else 0.0
        hi = (
            float(for_start[np.argmin(abs(for_start - length))]) + 0.001 / g
            if len(for_start)
            else length
        )
        result.append(LineString((p[0] + u * lo, p[0] + u * hi)).intersection(roof))
    return result


def clean_faces(roof, cuts, g):
    grid = 0.00001 / g
    border = shapely.set_precision(roof, grid)
    cells = [
        p
        for p in polygonize(shapely.union_all([border.boundary, *cuts], grid_size=grid))
        if border.covers(p.representative_point())
    ]
    # A hairline gap between two descriptions of one join cannot be a new roof face.
    while len(cells) > 1:
        small = min(range(len(cells)), key=lambda j: cells[j].area)
        face = cells[small]
        if face.area * g * g >= 0.4:
            break
        overlap = [
            face.boundary.intersection(p.boundary).length if j != small else 0
            for j, p in enumerate(cells)
        ]
        pick = int(np.argmax(overlap))
        if overlap[pick] <= 0:
            break
        merged = cells[pick].union(face)
        if merged.geom_type != "Polygon":
            break
        cells[pick] = merged
        cells.pop(small)
    return cells


def assemble(roof, g, parent, base, layout, reach):
    if layout is None:
        internal = []
    else:
        internal = [
            LineString([*r, r[0]])
            for f in layout["roofFaces"]
            for r in [f["ring"], *f["holes"]]
            if len(r) >= 3
        ]
    scaffold = shapely.union_all([roof.boundary, *internal], grid_size=0.00001 / g)
    cuts = anchored_segments(roof, base, scaffold, g, reach)
    faces = clean_faces(roof, [scaffold, *cuts], g)
    if not faces:
        faces = [roof]
    lines, seams = [], []
    for i, j, p in fold_spans(faces, g):
        if np.linalg.norm(p[1] - p[0]) * g < 0.12:
            continue
        support = []
        for kind, q, confidence in base:
            angle, share, _, dist = rails(p, q, g)
            if angle > 0.977 and share > 0.48 and dist < 0.22:
                support.append(
                    (share - 0.8 * dist + 0.10 * np.clip(confidence, 0, 1), kind, confidence)
                )
        if support:
            _, kind, confidence = max(support)
        else:
            kind, confidence = "unclassified", 0.0
        row = dict(
            id=f"join-{i + 1}-{j + 1}-{len(lines) + len(seams) + 1}",
            kind=kind,
            points=p.round(6).tolist(),
            faces=[f"face-{i + 1}", f"face-{j + 1}"],
            score=round(float(confidence), 4),
        )
        (seams if kind == "unclassified" else lines).append(row)
    nodes = np.array(
        [pt for r in lines if r["kind"] in ("hip", "ridge") for pt in r["points"]]
    ).reshape(-1, 2)
    peaks = []
    taken = set()
    for peak in parent["apexes"]:
        if not len(nodes):
            break
        dist = np.linalg.norm(nodes - peak["point"], axis=1) * g
        idx = dist.argmin()
        key = tuple(nodes[idx])
        if dist[idx] <= 0.8 and key not in taken:
            peaks.append(
                dict(
                    id=f"apex-{len(peaks) + 1}",
                    point=list(key),
                    score=float(peak.get("score", 0.5)),
                )
            )
            taken.add(key)
    return dict(
        lines=lines,
        apexes=peaks,
        roofFaces=[face_data(f, i, g) for i, f in enumerate(faces)],
        visibleSeams=seams,
        faceAudit=dict(openFolds=0, uncertainBoundaries=len(seams), status="candidate"),
    )


def hypotheses(roof, g, parent, surface_graph):
    older = evidence_lines(parent, g)
    yield "height or aerial planes", surface_graph
    for name, scaffold, reach in (
        ("observed joins", None, 2.4),
        ("observed joins and faces", parent, 1.1),
        ("extended joins and faces", parent, 3.8),
    ):
        yield name, assemble(roof, g, parent, older, scaffold, reach)
    # An independent surface supplies the supporting face geometry, while
    # photographic lines offer anchored, correctly typed eave returns.
    sources = dict(
        lines=parent["lines"] + surface_graph["lines"],
        apexes=parent["apexes"] + surface_graph["apexes"],
    )
    yield (
        "joined image and plane evidence",
        assemble(roof, g, sources, evidence_lines(sources, g), surface_graph, 2.4),
    )


def attributes(graph, parent, roof, g, field, measured_mode):
    sizes = np.array([f["areaM2"] for f in graph["roofFaces"]])
    x = [
        float(measured_mode),
        np.log1p(roof.area * g * g),
        len(sizes),
        np.mean(sizes < 2),
        np.min(sizes),
        len(graph["apexes"]),
    ]
    for k, kind in enumerate(KINDS):
        draws = [np.asarray(p["points"]) for p in graph["lines"] if p["kind"] == kind]
        original = [np.asarray(p["points"]) for p in parent["lines"] if p["kind"] == kind]
        lengths = [np.linalg.norm(p[1] - p[0]) * g for p in draws]
        heat = []
        hits = []
        for p in draws:
            samples = p[0] + np.linspace(0.13, 0.87, 9)[:, None] * (p[1] - p[0])
            heat.append(np.mean(field.at(k + 3, samples)))
            scores = [
                sh if an > 0.96 and dist < 0.55 else 0
                for an, sh, _, dist in (rails(p, q, g) for q in original)
            ]
            hits.append(max(scores, default=0))
        x.extend(
            [
                len(draws),
                len(original),
                sum(lengths),
                np.mean(lengths) if lengths else 0,
                np.mean(heat) if heat else 0,
                np.mean(hits) if hits else 0,
            ]
        )
    return x


def options(roof, g, parent, surface_graph, field, measured_mode):
    out = list(hypotheses(roof, g, parent, surface_graph))
    x = [
        [
            *attributes(graph, parent, roof, g, field, measured_mode),
            *(i == k for k in range(len(out))),
        ]
        for i, (_, graph) in enumerate(out)
    ]
    x = np.asarray(x, np.float32)
    return out, np.column_stack((x, x - np.mean(x, axis=0)))


def identity():
    return dict(
        code=DIGEST(__file__),
        weights=DIGEST(WEIGHTS),
        planes=DIGEST(plane.CARD),
        aerial=DIGEST(aerial.CARD),
        height=DIGEST(measured.CARD),
    )


@lru_cache(maxsize=2)
def _weights(content, identity_items):
    spec = json.loads(content)
    if spec["sha256"] != dict(identity_items) or spec["version"] != VERSION:
        raise ValueError("Connected-roof model registration differs")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return dict(f)


def registered():
    return _weights(CARD.read_bytes(), tuple(identity().items()))


def choose(photo, roof, g, parent, surface_graph, field):
    measured_mode = surface_graph["source"] == "registered heights and aerial"
    layouts, x = options(roof, g, parent, surface_graph, field, measured_mode)
    score = plane.rank.tree_scores(x, registered())
    name, graph = layouts[int(score.argmax())]
    return dict(
        **{
            k: v
            for k, v in graph.items()
            if k in ("lines", "roofFaces", "apexes", "visibleSeams", "faceAudit")
        },
        source=surface_graph["source"],
        layout=name,
        version=VERSION,
        status="supported roof geometry trial",
        checkpointSha256=DIGEST(CARD),
    )


def predict(photo, roof, g, surface=None):
    from . import scene_measured_valleys

    field = plane.field_model.infer(photo, roof, g)
    current = plane.predict(photo, roof, g, surface=surface, field=field)
    previous = (
        aerial.predict(photo, roof, g)
        if surface is None
        else scene_measured_valleys.predict(photo, roof, g, surface)
    )
    return choose(photo, roof, g, previous, current, field)

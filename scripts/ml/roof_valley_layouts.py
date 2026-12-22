"""Joint interpretation of ambiguous valley, hip and ridge junctions."""

import hashlib
import json
from functools import cache

import numpy as np

from . import roof_valley_choices as previous

VERSION = "valley-layouts-v1"
MODEL = previous.MODEL.with_name(VERSION)
ROLES = ("other", "valley", "hip", "ridge")


def predict(features, weights):
    raw = np.column_stack(
        [
            previous.base.logits(
                features, {name[3:]: v for name, v in weights.items() if name.startswith(f"c{k}_")}
            )
            for k in range(len(ROLES))
        ]
    )
    z = np.exp(raw - raw.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    file = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or tuple(card["roles"]) != ROLES
        or hashlib.sha256(file.read_bytes()).hexdigest() != card["sha256"]
    ):
        raise ValueError("Invalid joint roof weights")
    with np.load(file, allow_pickle=False) as a:
        return card, dict(a)


def support(path, p, band=0.43):
    """Coordinate agreement with a segment, allowing observations of part of a long fold."""
    step = path[1] - path[0]
    length = max(0.01, np.linalg.norm(step))
    axis = step / length
    t = (p - path[0]) @ axis
    lo, hi = t.min(1), t.max(1)
    overlap = np.maximum(0, np.minimum(hi, length) - np.maximum(lo, 0))
    across = np.abs((p - path[0]) @ (axis[::-1] * [-1, 1]))
    width = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    cosine = (hi - lo) / np.maximum(0.01, width)
    return np.clip(
        overlap / np.maximum(0.1, np.maximum(length * 0.4, width * 0.65)), 0, 1
    ) * np.exp(-((across.mean(1) / band) ** 2) - 22 * (1 - cosine))


def segment(path, p, x, scores):
    a = support(np.asarray(path), p)
    return np.r_[(scores * a[:, None]).max(0), (x[:, 4] * a).max()]


def rebuild(graph, shape, g, cells, folds, tops, method):
    """Commit one complete replacement. Every closed edge belongs to two cells."""
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union

    polygons = [Polygon(np.array(cell) / g) for cell in cells]
    if shape.interiors:
        for h in shape.interiors:
            polygons = [z.difference(Polygon(h)) for z in polygons]
    if not all(
        cell.geom_type == "Polygon" and cell.is_valid and cell.area * g * g > 0.18
        for cell in polygons
    ):
        return
    footprint = unary_union(polygons)
    if (
        footprint.symmetric_difference(shape).area * g * g > 0.0001
        or abs(sum(z.area for z in polygons) - shape.area) * g * g > 0.0001
    ):
        return
    faces = [
        dict(
            id=f"layout-face-{i}",
            ring=list(map(list, cell.exterior.coords[:-1])),
            holes=[list(map(list, h.coords[:-1])) for h in cell.interiors],
            areaM2=round(cell.area * g * g, 4),
        )
        for i, cell in enumerate(polygons)
    ]
    lines = []
    open_count = 0
    for kind, pts, prob in folds:
        axis = LineString(np.array(pts) / g)
        if kind == "valley" and shape.interiors and not shape.buffer(1e-5).covers(axis):
            # Stop on the first return, including very narrow openings near the tip.
            parts = axis.intersection(shape)
            parts = getattr(parts, "geoms", [parts])
            start = Point(axis.coords[0])
            first = next(
                (q for q in parts if q.geom_type == "LineString" and q.distance(start) < 1e-6), None
            )
            if first is None or (axis.length - first.length) * g > 0.8:
                return
            axis = first
        if axis.length * g < 0.6 or not shape.buffer(1e-5).covers(axis):
            return
        keys = [
            f["id"]
            for f, z in zip(faces, polygons, strict=True)
            if z.boundary.buffer(1e-5).covers(axis)
        ]
        line = dict(
            id=f"layout-{kind}-{len(lines)}",
            kind=kind,
            points=list(map(list, axis.coords)),
            source="joint aerial layout",
            score=round(float(prob), 5),
        )
        if len(keys) == 2:
            line["faces"] = keys
        elif kind == "valley" and not keys:
            inside = [
                f["id"] for f, z in zip(faces, polygons, strict=True) if z.buffer(1e-5).covers(axis)
            ]
            if len(inside) != 1:
                return
            line["openInFace"] = inside[0]
            open_count += 1
        else:
            return
        for v in lines:
            hit = LineString(v["points"]).intersection(axis)
            if not hit.is_empty and (
                hit.geom_type != "Point"
                or any(min(Point(t).distance(hit) for t in w["points"]) > 1e-5 for w in (v, line))
            ):
                return
        lines.append(line)
    apexes = [
        dict(id=f"layout-apex-{i}", point=(pt / g).tolist(), score=round(float(proba), 5))
        for i, (pt, proba) in enumerate(tops)
    ]
    return {
        **graph,
        "roofFaces": faces,
        "lines": lines,
        "apexes": apexes,
        "visibleSeams": [],
        "faceAudit": dict(
            status="needs review" if open_count else "segmented",
            uncertainBoundaries=0,
            openFolds=open_count,
        ),
        "status": "partial_trace" if open_count else graph.get("status", "partial_trace"),
        "valleyLayouts": dict(
            version=VERSION, method=method, review={}, superseded=[z["id"] for z in graph["lines"]]
        ),
    }


def bays(graph, shape, g, p, x, scores):
    """Three adjoining square hipped bays. Both gutters and all three fans must agree."""
    pts = np.asarray(shape.exterior.coords[:-1]) * g
    if len(pts) not in (6, 7) or shape.interiors:
        return
    sides = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(sides, axis=1)
    # The two long eaves share the outside corner opposite an inside return.
    i = int(np.argmax(lengths + np.roll(lengths, 1)))
    a, b, corner, *middle, c, d, opposite = np.roll(pts, -i - 1, axis=0)
    if middle and np.linalg.norm(corner - middle[0]) > 0.48:
        return
    # Drop perpendiculars to the *measured* long eaves. Keep the short bevel
    # fully inside the adjacent cell's outer ring.
    tips = [corner, middle[0] if middle else corner]
    feet = []
    for far, tip in zip((a, d), tips, strict=True):
        axis = far - opposite
        ratio = (tip - opposite) @ axis / max(0.01, axis @ axis)
        if not 0.40 < ratio < 0.60:
            return
        feet.append(opposite + ratio * axis)
    left, right = feet
    joins = []
    for stop, tip in zip(feet, tips, strict=True):
        evidence = segment([tip, stop], p, x, scores)
        if evidence[4] < 0.48 or evidence[2] > 0.42 or evidence[3] > 0.48:
            return
        joins.append(("valley", [tip, stop], evidence[4]))
    cells = []
    fans = []
    peaks = []
    for vertices in ([a, b, corner, left], [tips[1], c, d, right], [left, corner, right, opposite]):
        ring = np.array(vertices)
        steps = np.roll(ring, -1, axis=0) - ring
        span = np.linalg.norm(steps, axis=1)
        if span.min() < 2.4 or span.max() > 1.32 * span.min():
            return
        direction = steps / span[:, None]
        if np.max(abs((direction * np.roll(direction, 1, axis=0)).sum(1))) > 0.22:
            return
        centre = ring.mean(0)
        strengths = []
        for j, point in enumerate(ring):
            edge = [centre, point]
            strength = segment(edge, p, x, scores)[2]
            strengths.append(strength)
            fans.append(("hip", edge, strength))
            extra = (
                middle
                if np.array_equal(point, corner) and np.array_equal(ring[(j + 1) % 4], right)
                else []
            )
            cells.append([centre, point, *extra, ring[(j + 1) % 4]])
        if sum(s > 0.32 for s in strengths) < 2:
            return
        peaks.append((centre, np.mean(strengths)))
    if sum(q[2] > 0.26 for q in fans) < 8:
        return
    return rebuild(graph, shape, g, cells, joins + fans, peaks, "adjoining hip roofs")


def cross_gables(graph, shape, g, p, x, scores):
    """A cross gable needs two visible, intersecting ridges and a return in every quadrant."""
    from shapely.geometry import Polygon

    points = np.asarray(shape.exterior.coords[:-1]) * g
    if len(points) != 4 or any(abs(Polygon(h).area) * g * g > 0.025 for h in shape.interiors):
        return
    sides = np.roll(points, -1, axis=0) - points
    sizes = np.linalg.norm(sides, axis=1)
    if sizes.min() < 6 or sizes.max() > sizes.min() * 2:
        return
    axes = sides / sizes[:, None]
    if np.max(abs((axes * np.roll(axes, -1, axis=0)).sum(1))) > 0.06:
        return
    stops = points + sides * 0.5
    centre = stops.mean(0)
    tips = p[np.maximum(scores[:, 1], scores[:, 3]) > 0.48].reshape(-1, 2)
    close = tips[np.linalg.norm(tips - centre, axis=1) < 0.55]
    if len(close) >= 4:
        centre = (centre + np.median(close, axis=0)) / 2
    ridges = []
    for end in stops:
        # A single observation can span both sides of the junction.
        evidence = segment([centre, end], p, x, scores)
        if evidence[3] < 0.35 or evidence[4] < 0.32:
            return
        ridges.append(("ridge", [centre, end], evidence[3]))
    if np.mean([r[2] for r in ridges]) < 0.57:
        return
    # Do not invent four valleys from ridge evidence. Infer the inset of
    # opposite gables from the photographed ends across all four quadrants.
    dirs = axes - np.roll(axes, 1, axis=0)
    dirs = -dirs / np.linalg.norm(dirs, axis=1)[:, None]
    arms = []
    radii = []
    for ray in dirs:
        path = [centre, centre + ray * sizes.min() * 0.45]
        values = support(np.asarray(path), p, band=0.83) * scores[:, 1]
        if values.max() < 0.22:
            return
        reach = ((p - centre) @ ray).max(1)
        near = reach[
            (values >= 0.4 * values.max())
            & (reach > 0.26 * sizes.min())
            & (reach < 0.60 * sizes.min())
        ]
        if len(near):
            radii.append(np.median(near))
        arms.append(values.max())
    if len(radii) < 3 or np.mean(arms) < 0.41:
        return
    radius = min(radii)  # only extrapolate as far as the shortest supported arm
    cells = [[centre, stops[j - 1], point, stops[j]] for j, point in enumerate(points)]
    # A reliable existing outlet fixes the pitch ratio of the mirrored
    # arms. Preserve that stop instead of assuming equal slopes.
    best = 0.54
    targets = centre + dirs * radius
    for q in previous.base.previous(graph):
        path = np.asarray(q["points"]) * g
        prob = segment(path, p, x, scores)[1]
        far = path[np.linalg.norm(path - centre, axis=1).argmax()]
        delta = far - centre
        if (
            prob <= best
            or abs(np.linalg.norm(delta) - radius) > 0.6
            or np.min(np.linalg.norm(dirs * radius - delta, axis=1)) > 0.85
        ):
            continue
        if np.min(np.linalg.norm(path - centre, axis=1)) > 1.0:
            continue
        frame = axes[:2]
        projected = np.sign(dirs @ frame.T) * abs(frame @ delta)
        # Blend equal-pitch geometry with the estimated pitch ratio on the
        # three unobserved returns. Keep the observed point exactly.
        targets = centre + (projected @ frame + dirs * radius) / 2
        targets[np.argmin(np.linalg.norm(targets - far, axis=1))] = far
        best = prob
    folds = ridges + [
        ("valley", [centre, target], v) for target, v in zip(targets, arms, strict=True)
    ]
    return rebuild(
        graph,
        shape,
        g,
        cells,
        folds,
        [(centre, np.mean([v[2] for v in ridges]))],
        "crossing gables",
    )


def inset_gable(graph, shape, g, p, x, scores):
    """A short projection can end in a gable instead of two tiny hips and a stub ridge."""
    points = np.asarray(shape.exterior.coords[:-1]) * g
    if len(points) != 8 or shape.interiors:
        return
    for j in range(len(points)):
        a, b, c, d, e, f, h, i = np.roll(points, j, axis=0)
        v = c - b
        width = np.linalg.norm(v)
        if width < 2.4:
            continue
        axis = v / width
        mid = (b + c) / 2
        normal = (a + d) / 2 - mid
        inset = np.linalg.norm(normal)
        if inset < 0.22 or inset > 0.5 * width or abs(axis @ normal) > 0.1 * inset:
            continue
        normal /= inset
        if (
            max(np.linalg.norm(a - b - normal * inset), np.linalg.norm(d - c - normal * inset))
            > 0.15
        ):
            continue
        # Test the main four eaves and preserve their actual supported hips.
        big = np.array([e, f, h, i])
        sides = np.roll(big, -1, axis=0) - big
        span = np.linalg.norm(sides, axis=1)
        if (
            span.min() < width
            or abs(axis @ (e - i)) < 0.994 * span[3]
            or min(np.linalg.norm(i - a), np.linalg.norm(e - d)) < 0.65
        ):
            continue
        if min((e - d) @ axis, (a - i) @ axis) < 0.62:
            continue
        if (
            max(abs((sides @ axis)[[0, 2]])) > 0.2
            or abs((a - i) @ normal) > 0.2
            or abs((d - e) @ normal) > 0.2
        ):
            continue
        if span[3] - span[0] < 0.75:
            continue
        one = (e + f) / 2 - axis * span[0] * 0.5
        two = (i + h) / 2 + axis * span[2] * 0.5
        if (one - two) @ axis < 0.6:
            continue
        hips = [
            ("hip", [a1, a2], segment([a1, a2], p, x, scores)[2])
            for a1, a2 in zip(big, [one, one, two, two], strict=True)
        ]
        if sum(z[2] > 0.38 for z in hips) < 3:
            continue
        # The centreline must be observed from the short gable eave.
        along = (p - mid) @ normal
        sidespan = abs((p - mid) @ axis).max(1)
        crest = (
            (scores[:, 3] > 0.23)
            & (sidespan < 0.42)
            & (along.min(1) < 0.8)
            & (along.min(1) > -0.25)
            & (along.max(1) > inset + width * 0.38)
        )
        if not crest.any():
            continue
        # A short ridge can fade before its junction. Snap its far end
        # to the photographed return with support from both slopes.
        peak = mid + normal * np.max(along[crest])
        gap = np.linalg.norm(p - peak, axis=2)
        seat = (abs(along - along[crest].max()) < 0.65) & (gap < 0.7) & (scores[:, 1, None] > 0.2)
        if seat.any():
            strength = np.where(seat, scores[:, 1, None] - 0.18 * gap, -1.0)
            peak = p[np.unravel_index(strength.argmax(), strength.shape)]
        pair = []
        for rim in (a, d):
            support_at = segment([rim, peak], p, x, scores)
            if support_at[4] < 0.23 or support_at[1] < 0.045:
                break
            pair.append(("valley", [rim, peak], support_at[1]))
        if len(pair) < 2 or max(t[2] for t in pair) < 0.33:
            continue
        cells = [
            [a, b, mid, peak],
            [mid, c, d, peak],
            [peak, d, e, one, two, i, a],
            [e, f, one],
            [f, h, two, one],
            [h, i, two],
        ]
        folds = (
            hips
            + pair
            + [
                ("ridge", [mid, peak], scores[crest, 3].max()),
                ("ridge", [one, two], segment([one, two], p, x, scores)[3]),
            ]
        )
        result = rebuild(
            graph,
            shape,
            g,
            cells,
            folds,
            [
                (peak, scores[crest, 3].max()),
                (one, np.mean([z[2] for z in hips[:2]])),
                (two, np.mean([z[2] for z in hips[2:]])),
            ],
            "projecting gable",
        )
        if result is not None:
            return result


def uncertain(graph, g, p, x, scores):
    """Retain the subdivision but abstain on a group of unsupported template roles."""
    weak = {}
    for v in graph["lines"]:
        if (
            v["kind"] != "valley"
            or v.get("source") != "pitched layout for review"
            or previous.base.wings.protected(v)
        ):
            continue
        path = np.array(v["points"]) * g
        if len(path) != 2:
            continue
        evidence = segment(path, p, x, scores)
        if evidence[1] < 0.005 and evidence[4] < 0.10:
            weak[v["id"]] = round(float(evidence[1]), 6)
    if len(weak) < 2:
        return {}
    # Never use weak local contrast on its own to remove a real return
    # under a tree. Demand a pattern across the roof and its incident crests.
    structural = [
        z for z in graph["lines"] if z["kind"] in ("hip", "ridge") and len(z["points"]) == 2
    ]
    if not structural:
        return {}
    stems = [np.asarray(z["points"]) * g for z in structural]
    agreement = np.array(
        [
            segment(t, p, x, scores)[ROLES.index(z["kind"])]
            for t, z in zip(stems, structural, strict=True)
        ]
    )
    if len(weak) < 3 and agreement.max() > 0.25:
        return {}
    for q in graph["lines"]:
        if q["id"] in weak:
            dist = np.linalg.norm(
                np.array(stems)[:, :, None] - np.array(q["points"]) * g, axis=3
            ).min((1, 2))
            if np.any((dist < 0.18) & (agreement > 0.32)):
                del weak[q["id"]]
    return weak


def seated(graph, shape, g, p, x, scores):
    """Compare photographed segments only after fixing their stops on the drawn graph."""
    from shapely.geometry import LineString, Point

    stems = [q for q in graph["lines"] if q["kind"] in ("hip", "ridge") and len(q["points"]) == 2]
    if not stems:
        return
    pathlines = [np.asarray(z["points"]) * g for z in stems]
    probs = np.array(
        [
            segment(t, p, x, scores)[ROLES.index(z["kind"])]
            for t, z in zip(pathlines, stems, strict=True)
        ]
    )
    nodes = np.asarray(pathlines).reshape(-1, 2)
    strength = probs.repeat(2)
    for k in np.argsort(-scores[:, 1]):
        value = scores[k, 1]
        if value < 0.42:
            break
        if x[k, 1] < 0.85 or x[k, 4] < 0.36 or x[k, 0] < 2.3 or x[k, 20] > 0.40:
            continue
        line = p[k].copy()
        stops = []
        for j, pt in enumerate(line):
            dv = np.linalg.norm(nodes - pt, axis=1)
            idx = np.argmax(strength - 0.75 * dv)
            if dv[idx] < 0.52 and strength[idx] > 0.24:
                line[j] = nodes[idx]
                stops.append(strength[idx])
                continue
            rim = shape.boundary
            pos = Point(pt / g)
            if rim.distance(pos) * g < 0.24:
                line[j] = np.array(rim.interpolate(rim.project(pos)).coords[0]) * g
                stops.append(0.0)
        if len(stops) != 2 or max(stops) < 0.41:
            continue
        if segment(line, p, x, scores)[1] < 0.33:
            continue
        trial = previous.attach(graph, line, shape, g, float(value))
        if trial is None:
            continue
        q = trial["lines"][-1]
        if np.linalg.norm(np.asarray(q["points"]) * g - line) > 0.02:
            continue
        proposed = LineString(q["points"])
        if any(proposed.crosses(LineString(z["points"])) for z in graph["lines"]):
            continue
        return {**trial, "lines": [*trial["lines"][:-1], {**q, "source": "joint aerial layout"}]}


def opposing_returns(graph, shape, g, p, x, scores):
    """Fit a long gutter beside a hip using evidence for both distinct creases.

    A raw diagonal can drift onto a hip. Its inner stop must be an observed
    cross-slope turn on a return, and both stops must lie on the same face.
    """
    from shapely.geometry import LineString, Point, Polygon

    outer = np.flatnonzero(
        (x[:, 0] > 4)
        & (x[:, 1] > 0.90)
        & (x[:, 2] < 0.07)
        & (x[:, 4] > 0.65)
        & (x[:, 5] > 1.65)
        & (scores[:, 1] > 0.19)
    )
    turns = np.flatnonzero((scores[:, 1] > 0.52) & (x[:, 4] > 0.5) & (x[:, 2] < 0.1))
    hips = p[scores[:, 2] > 0.65]
    if not len(outer) or not len(turns) or not len(hips):
        return
    ridge = [np.asarray(z["points"]) * g for z in graph["lines"] if z["kind"] == "ridge"]
    if not ridge:
        return
    for i in outer[np.argsort(-x[outer, 5])]:
        edge = p[i]
        axis = (edge[1] - edge[0]) / x[i, 0]
        # Keep the hip where there really are separate abutting roof pitches.
        parallel = previous.base.pairs.folds.same_branch
        if not (parallel(edge, hips, tolerance=1.9) & ~parallel(edge, hips, tolerance=0.6)).any():
            continue
        for j in turns:
            if abs(axis @ (p[j, 1] - p[j, 0])) > 0.35 * x[j, 0]:
                continue
            for pt in p[j]:
                dist = np.linalg.norm(edge - pt, axis=1)
                if (
                    not 0.22 < dist.min() < 1.0
                    or np.linalg.norm(np.vstack(ridge) - pt, axis=1).min() > 1.0
                ):
                    continue
                stop = edge[dist.argmax()]
                if max(shape.boundary.distance(Point(k / g)) * g for k in (stop, pt)) > 0.08:
                    continue
                span = LineString(np.stack([stop, pt]) / g)
                for f in graph.get("roofFaces", []):
                    cell = Polygon(f["ring"], f.get("holes", []))
                    if not cell.is_valid or not cell.buffer(0.035 / g).covers(span):
                        continue
                    # A very narrow slot may split off a subpixel fragment.
                    # Keep only the continuous observed run within this face.
                    parts = cell.intersection(span)
                    run = max(
                        getattr(parts, "geoms", [parts]), key=lambda t: t.length, default=None
                    )
                    if (
                        run is None
                        or run.geom_type != "LineString"
                        or (span.length - run.length) * g > 0.035
                    ):
                        continue
                    path = np.array(run.coords)[[0, -1]] * g
                    trial = previous.attach(graph, path, shape, g, float(scores[j, 1]))
                    if trial is None:
                        continue
                    line = trial["lines"][-1]
                    if any(
                        LineString(line["points"]).crosses(LineString(z["points"]))
                        for z in graph["lines"]
                    ):
                        continue
                    return {
                        **trial,
                        "lines": [*trial["lines"][:-1], {**line, "source": "joint aerial layout"}],
                    }


def eligible(graph, shape, g):
    return (
        not graph.get("valleyLayouts")
        and not graph.get("canopyEave")
        and previous.base.active({**graph, "interiorValleys": None}, shape, g)
        and graph.get("roofForm", {}).get("family") == "pitched"
        and not any(
            previous.base.wings.protected(q)
            for q in (*graph["lines"], *graph.get("visibleSeams", []))
        )
    )


def apply(graph, shape, g, p, x, scores):
    if not len(p) or not eligible(graph, shape, g):
        return graph
    if all(q["kind"] in ROLES[1:] for q in graph["lines"]):
        for fn in (bays, cross_gables, inset_gable):
            trial = fn(graph, shape, g, p, x, scores)
            if trial is not None:
                return trial
    hold = uncertain(graph, g, p, x, scores)
    proposal = opposing_returns(graph, shape, g, p, x, scores) or seated(
        graph, shape, g, p, x, scores
    )
    if not hold and not proposal:
        return graph
    result = proposal or graph
    if hold:
        seams = [
            {
                **q,
                "possibleKind": "valley",
                "kind": "unclassified",
                "reviewOnly": True,
                "reviewReason": "Several adjacent template valleys lack a supporting crease or connected crest.",
            }
            for q in result["lines"]
            if q["id"] in hold
        ]
        audit = result.get("faceAudit", {})
        result = {
            **result,
            "lines": [q for q in result["lines"] if q["id"] not in hold],
            "visibleSeams": [*result.get("visibleSeams", []), *seams],
            "faceAudit": {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(seams),
            },
        }
    return {
        **result,
        "valleyLayouts": dict(
            version=VERSION,
            method="joint endpoints" if proposal else "uncertain crease roles",
            review=hold,
        ),
    }


def revise(graph, photo, shape, g):
    if not eligible(graph, shape, g):
        return graph
    p, x, n = previous.base.observe(photo, shape, g)
    if not n:
        return graph
    return apply(graph, shape, g, p, x, predict(previous.context(p, x), registered()[1]))


def drawing(parent, photo, roof, g):
    graph = previous.drawing(parent, photo, roof, g)
    return revise(graph, photo, previous.base.first.active(roof, graph), g)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "valley-layouts"
    parent = previous.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="valley-choices" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return parent
    return revise(parent, photo, previous.base.first.active(roof, parent), g)

"""Find both crests at a photographed roof step, including a crest absent from the input drawing."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_endpoint_completion as base
from . import roof_gable_terminal_bearing as parent

VERSION = "offset-gable-steps-v26"
REGISTRATION = base.REGISTRATION.with_name(VERSION + ".json")
WEIGHTS = base.REGISTRATION.with_name("offset-gable-crest-weights-v26.json")
normal = base.geometry.perpendicular
unit = base.unit


def wing(frame, centre, u):
    """Find a level crest on this wing from returns at least 1.7 m beyond the suspected shadow."""
    n = normal(u)
    rel = frame.xyz[:, :2] - centre
    s, d = rel @ u, rel @ n
    mask = (s > 1.75) & (s < 4.90) & (abs(d) <= 7.4)
    d, z = d[mask], frame.xyz[mask, 2]
    if len(z) < 45:
        return None
    offsets = np.arange(-7, 7.01, 0.25)
    h = np.full(len(offsets), np.nan)
    for i, x in enumerate(offsets):
        values = z[abs(d - x) < 0.24]
        if len(values) >= 4:
            h[i] = np.median(values)
    # A high eave or a tree can look like a peak. The supervised two-face fit
    # below also requires a level crest, low residual and returns on both flanks.
    relief = h[4:-4] - np.maximum(h[:-8], h[8:])
    peaks = np.flatnonzero(np.isfinite(relief) & (relief >= 0.11))
    best = None
    tried = []
    for i in sorted(peaks, key=lambda i: -relief[i]):
        off = offsets[i + 4]
        if any(abs(off - x) < 0.72 for x in tried):
            continue
        tried.append(off)
        axis = centre + off * n + np.array([[1.65], [5.05]]) * u
        if not frame.roof.buffer(0.1 / frame.g).covers(LineString(axis / frame.g)):
            continue
        fit = base.planes.fit(frame.xyz, axis, width=1.50, search=0.56)
        if fit is None or not (fit.left >= 0.13 and fit.right <= -0.13):
            continue
        axis = axis + fit.offset * n
        probability = base.probability(base.features(frame.xyz, axis), frame.crest)
        if probability < frame.crest["threshold"]:
            continue
        value = probability - 0.015 * abs(off) - fit.residual
        if best is None or value > best[0]:
            best = (value, axis, probability)
    return None if best is None else best[1:]


def step_stations(frame, edge, u):
    """A grade break must persist across several transverse stations and both inward approaches."""
    across, width = unit(edge)
    rel = frame.xyz[:, :2] - edge[0]
    d, s = rel @ across, rel @ u
    z = frame.xyz[:, 2]
    records = []
    for t in np.linspace(0.10, 0.90, 7):
        near = abs(d - width * t) < min(0.36, 0.18 * width)
        k = near & (abs(s) < 1.9)
        if k.sum() < 12:
            continue
        along, heights = s[k], z[k]
        readings = []
        for sign in (-1, 1):
            dist = along * sign
            vals = []
            for a, b in ((0.17, 0.91), (0.98, 1.85)):
                selected = heights[(dist > a) & (dist < b)]
                if len(selected) < 2:
                    break
                vals.append(np.median(selected))
            if len(vals) != 2 or abs(vals[0] - vals[1]) > 0.175:
                break
            readings.append(vals[0])
        if len(readings) == 2 and abs(jump := readings[1] - readings[0]) >= 0.22:
            records.append([round(float(t * width), 3), round(float(jump), 3)])
    if len(records) < 3 or records[-1][0] - records[0][0] < 0.48:
        return None
    return records


def registered_axis(frame, physical, centre, direction):
    """Locate a measured crest in the photo grid from a ridge cap or a symmetric gable span."""
    n = normal(direction)
    guides = []
    for q in frame.image.lines:
        v, length = unit(q)
        if length < 2.5 or abs(direction @ v) < 0.985:
            continue
        along = (q - centre) @ direction
        distances = abs((q - physical.mean(0)) @ n)
        if min(along) > 4.0 or max(along) < 2.1 or min(along) < -1.8 or max(distances) > 1.0:
            continue
        light = base.contrast(frame, q)
        if light >= 10:
            guides.append((min(length, 8) * min(light, 45) / (1 + np.mean(distances)), q))
    if guides:
        q = max(guides, key=lambda item: item[0])[1]
        return q, q[np.argmin((q - centre) @ direction)]
    # On a simple symmetric gable the midpoint between its parallel eaves is
    # observable even if its ridge cap and cladding have almost the same colour.
    midpoints = []
    for at in (2.0, 3.3, 4.6):
        point = centre + at * direction
        cut = LineString([point - 14 * n, point + 14 * n])
        hits = frame.roof.intersection(LineString(np.asarray(cut.coords) / frame.g))
        if hits.geom_type != "LineString" or hits.is_empty:
            return physical, None
        ends = np.asarray(hits.coords)[[0, -1]] * frame.g
        width = np.linalg.norm(ends[1] - ends[0])
        if not 4 <= width <= 15:
            return physical, None
        midpoints.append(ends.mean(0))
    offsets = (np.asarray(midpoints) - physical.mean(0)) @ n
    if np.ptp(offsets) > 0.22 or max(abs(offsets)) > 0.66:
        return physical, None
    fit = base.planes.fit(frame.xyz, physical)
    if fit is None or min(fit.left, -fit.right) < 0.73 * max(fit.left, -fit.right):
        return physical, None
    return physical + np.median(offsets) * n, None


def cut_candidate(frame, row, u):
    p = np.asarray(row["points"]) * frame.g
    centre = p.mean(0)
    sides = [wing(frame, centre, sign * u) for sign in (-1, 1)]
    if any(v is None for v in sides):
        return None
    hints = [
        registered_axis(frame, item[0], centre, sign * u)
        for sign, item in zip((-1, 1), sides, strict=True)
    ]
    a, b = [h[0] for h in hints]
    n = normal(u)
    width = abs((a[0] - b[0]) @ n)
    if not 0.80 <= width <= 7.75:
        return None
    offsets = np.sort((p - centre) @ n)
    wing_offsets = np.sort((np.array([a[0], b[0]]) - centre) @ n)
    if min(offsets[1], wing_offsets[1]) - max(offsets[0], wing_offsets[0]) < 0.42 * min(
        np.ptp(offsets), width
    ):
        return None
    best = None
    corners = frame.corners
    for offset in np.arange(-1.8, 1.81, 0.15):
        location = centre + offset * u
        cut = np.array([location - n, location + n])
        edge = np.array([base.intersection(line, cut) for line in (a, b)])
        if not frame.roof.buffer(0.03 / frame.g).covers(LineString(edge / frame.g)):
            continue
        light = base.contrast(frame, edge)
        if not np.isfinite(light) or light < 8:
            continue
        # Give priority to the photographed step at a roof return. A parallel
        # shadow alone cannot establish where the gable ends.
        transverse = abs((corners - edge[0]) @ n)
        near = transverse < width + 4
        if not near.any():
            continue
        corner_distance = min(abs((corners[near] - edge[0]) @ u))
        if corner_distance > 1.35:
            continue
        physical_edge = np.array([v[0][0] + ((location - v[0][0]) @ u) * u for v in sides])
        jumps = step_stations(frame, physical_edge, u)
        if jumps is None:
            continue
        score = (
            min(light, 70) / 35 + 0.30 * len(jumps) - 0.80 * corner_distance - 0.12 * abs(offset)
        )
        caps = [abs((h[1] - location) @ u) for h in hints if h[1] is not None]
        if caps:
            score -= 1.6 * np.mean(caps)
        if best is None or score > best[0]:
            best = (
                score,
                dict(
                    edge=edge,
                    dirs=[
                        unit(line)[0] * (1 if unit(line)[0] @ di > 0 else -1)
                        for line, di in zip((a, b), (-u, u), strict=True)
                    ],
                    confidence=[v[1] for v in sides],
                    jumps=jumps,
                    light=round(light, 2),
                ),
            )
    return best


def same_wing(frame, line, tip, u):
    p = np.asarray(line["points"]) * frame.g
    v, length = unit(p)
    if length < 1.45 or abs(v @ u) < 0.925:
        return None
    along = (p - tip) @ u
    span = np.sort(along)
    if span[0] > 6.4 or span[0] < -1.85 or span[1] < 2.25:
        return None
    near = int(np.argmin(along))
    # Measure the actual ridge close to the step. An earlier jog may make the
    # whole fitted segment deviate from the terminal wing.
    proj = tip + np.clip(2.25, *span) * u
    axis_error = LineString(p).distance(Point(proj))
    lateral = abs((p[near] - tip) @ normal(u))
    if axis_error > 0.84 or lateral > 1.05:
        return None
    return max(0.0, span[0]) + 2 * axis_error + lateral, near


def new_ridge(frame, tip, u):
    ray = LineString([tip + 0.25 * u, tip + 28 * u])
    intersection = ray.intersection(LineString(frame.outline))
    hits = intersection.geoms if intersection.geom_type == "MultiPoint" else [intersection]
    reaches = [
        (np.asarray(x.coords[0]) - tip) @ u
        for x in hits
        if x.geom_type == "Point" and not x.is_empty
    ]
    if not reaches:
        return None
    reach = min(reaches)
    if not 3.5 <= reach <= 16:
        return None
    end = tip + reach * u
    if not frame.roof.buffer(0.01 / frame.g).covers(LineString(np.array([tip, end]) / frame.g)):
        return None
    # The ray must end on a gable end, not a sloping hip or a corner.
    for a, b in zip(frame.outline[:-1], frame.outline[1:], strict=True):
        if LineString([a, b]).distance(Point(end)) < 0.06:
            v, length = unit(np.array([a, b]))
            if (
                abs(v @ u) > 0.38
                or length < 2
                or min(np.linalg.norm(end - a), np.linalg.norm(end - b)) < 0.50
            ):
                return None
    for t in np.linspace(0.35, reach - 3.0, max(2, int(np.ceil(reach / 2)))):
        section = tip + np.array([[t], [t + 2.65]]) * u
        if (
            base.probability(base.features(frame.xyz, section), frame.crest)
            < frame.crest["threshold"]
        ):
            return None
    return np.array([tip, end])


def matches_shadow(frame, edge, row):
    return bool(base.shadows_at(frame, edge, [row]))


def footprint_steps(frame):
    # Two inward, opposite-facing eave corners can delimit a step even when the
    # valley detector never produced a mark at this interface.
    points = frame.corners[:-1]
    incoming = points - np.roll(points, 1, axis=0)
    outgoing = np.roll(points, -1, axis=0) - points
    direction = np.sign(
        np.sum(points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1])
    )
    turns = direction * (incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0])
    indices = np.flatnonzero(turns < -0.6)
    for i in indices:
        inward = incoming[i] / np.linalg.norm(incoming[i]) - outgoing[i] / np.linalg.norm(
            outgoing[i]
        )
        for j in indices[indices > i]:
            opposite = incoming[j] / np.linalg.norm(incoming[j]) - outgoing[j] / np.linalg.norm(
                outgoing[j]
            )
            p = points[[i, j]]
            _, length = unit(p)
            if (
                inward @ opposite < -0.85
                and 1.6 <= length <= 9.2
                and frame.roof.buffer(0.02 / frame.g).covers(LineString(p / frame.g))
            ):
                yield dict(points=(p / frame.g).tolist())


def fix_layer(frame, layer):
    lines = {r["id"]: r for r in layer["lines"]}
    if len(lines) != len(layer["lines"]):
        raise ValueError("Duplicate fold line IDs")
    frozen = base.parent.weighted.pending(layer)
    frozen.update(k for j in layer.get("gableAbutments", []) for k in j["ridges"])
    frozen.update(
        r["after"]["id"] for edit in layer.get("endpointCompletionEdits", []) for r in edit["lines"]
    )
    frozen.update(
        r["id"]
        for r in lines.values()
        if r.get("checked") or r.get("humanEdited") or r.get("source") not in base.MACHINE
    )
    valleys = [r for r in lines.values() if r["kind"] == "valley" and r["id"] not in frozen]
    proposals = []
    for row in [*valleys, *footprint_steps(frame)]:
        v, length = unit(np.asarray(row["points"]) * frame.g)
        if not 1.4 <= length <= 9:
            continue
        for u in frame.axes:
            if abs(u @ v) > 0.69:
                continue
            key = tuple(np.asarray(row["points"]).ravel()) + tuple(u)
            if key not in frame.cache:
                frame.cache[key] = cut_candidate(frame, row, u)
            found = frame.cache[key]
            if found:
                proposals.append(found)
    edits = []
    apexes = layer["apexes"]
    joins = list(layer["gableAbutments"])
    for _, p in sorted(proposals, key=lambda x: -x[0]):
        edge = p["edge"]
        removed = [v["id"] for v in valleys if v["id"] in lines and matches_shadow(frame, edge, v)]
        if any(
            np.linalg.norm(edge.mean(0) - np.asarray(j["visibleJoinPoints"]).mean(0) * frame.g)
            < 1.2
            for j in joins
        ):
            continue
        moves, added, ids = [], [], []
        for tip, u in zip(edge, p["dirs"], strict=True):
            matches = [
                (match[0], key, match[1])
                for key, r in lines.items()
                if r["kind"] == "ridge" and (match := same_wing(frame, r, tip, u))
            ]
            if matches:
                _, key, i = min(matches)
                if key in frozen or key in ids:
                    break
                moves.append((key, i, tip))
            else:
                geom = new_ridge(frame, tip, u)
                if geom is None:
                    break
                new = LineString(geom)
                obstructed = False
                for key, r in lines.items():
                    if key in removed:
                        continue
                    other = np.asarray(r["points"]) * frame.g
                    overlap = new.intersection(
                        LineString(other).buffer(0.48, cap_style="flat")
                    ).length
                    if r["kind"] == "ridge" and abs(unit(other)[0] @ u) > 0.945 and overlap > 0.75:
                        obstructed = True
                        break
                    cross = new.intersection(LineString(other))
                    if not cross.is_empty and all(cross.distance(Point(v)) > 0.15 for v in geom):
                        obstructed = True
                        break
                if obstructed:
                    break
                points = (geom / frame.g).round(4).tolist()
                key = "gable-ridge-" + hashlib.sha256(json.dumps(points).encode()).hexdigest()[:12]
                added.append(
                    dict(
                        id=key,
                        kind="ridge",
                        source="surveyedGableWing",
                        points=points,
                        score=round(float(p["confidence"][len(ids)]), 6),
                    )
                )
            ids.append(key)
        if (
            len(ids) != 2
            or not moves
            or (
                not removed
                and not added
                and max(
                    np.linalg.norm(np.asarray(lines[k]["points"][i]) * frame.g - tip)
                    for k, i, tip in moves
                )
                < 0.55
            )
        ):
            continue
        before = {k: lines[k] for k, _, _ in moves}
        shadows = [lines[k] for k in removed]
        adjusted = base.publish(frame, lines, apexes, dict(ends=moves, removed=removed))
        if adjusted is None:
            # A wing may already terminate exactly on the step. In that case
            # only the separately verified missing ridge needs to be inserted.
            if (
                not added
                or removed
                or any(
                    np.linalg.norm(np.asarray(lines[k]["points"][i]) * frame.g - tip) >= 0.02
                    for k, i, tip in moves
                )
            ):
                continue
        else:
            apexes = adjusted
        for r in added:
            lines[r["id"]] = r
        frozen.update(ids)
        # The public endpoints are always the exact coordinates in the graph.
        ends = [
            min(lines[k]["points"], key=lambda pt: np.linalg.norm(np.asarray(pt) * frame.g - tip))
            for k, tip in zip(ids, edge, strict=True)
        ]
        joins.append(
            dict(
                kind="gable_abutment",
                ridges=ids,
                visibleJoinPoints=ends,
                removedValleys=[dict(line=r) for r in shadows],
                evidence="surveyed_offset_gable",
            )
        )
        edits.append(
            dict(
                edge=ends,
                ridges=ids,
                updated=[dict(before=v, after=lines[k]) for k, v in before.items()],
                added=added,
                removed=shadows,
                earlierCrestScores=[round(float(x), 4) for x in p["confidence"]],
                heightJumpsM=p["jumps"],
                nativeContrast=p["light"],
            )
        )
    return {
        **layer,
        "lines": list(lines.values()),
        "apexes": apexes,
        "gableAbutments": joins,
        "offsetGableEdits": edits,
    }


class Frame:
    def __init__(self, photo, roof, g, xyz, original, crest):
        self.image = base.parent.Aerial(photo, roof, g, original)
        self.roof, self.g, self.xyz, self.crest = roof, g, xyz, crest
        self.weights = base.load_weights(
            base.REGISTRATION.read_bytes(),
            base.REGISTRATION.with_name("surveyed-endpoint-weights-v25.json").read_bytes(),
        )
        self.outline = np.asarray(roof.exterior.coords) * g
        self.corners = np.asarray(roof.simplify(0.32 / g).exterior.coords) * g
        sides = np.diff(self.corners, axis=0)
        v = sides[np.argmax(np.linalg.norm(sides, axis=1))]
        u = v / np.linalg.norm(v)
        self.axes = [u, normal(u)]
        self.cache = {}


@lru_cache(maxsize=2)
def checkpoint(card, weights, model_hash, parent_hash):
    registered = json.loads(card)
    if (
        registered["code"] != model_hash
        or registered["parent"] != parent_hash
        or registered["weights"] != hashlib.sha256(weights).hexdigest()
    ):
        raise ValueError("Offset gable model does not match its registered weights and parent")
    return json.loads(weights)["ridge"]


def apply(photo, roof, g, graph, xyz=None, original=None):
    digest = base.parent.weighted.file_hash
    if graph.get("version") != parent.VERSION or graph.get("checkpointSha256") != digest(
        parent.REGISTRATION
    ):
        raise ValueError("Offset gable correction needs the v25.1 graph")
    weights = checkpoint(
        REGISTRATION.read_bytes(), WEIGHTS.read_bytes(), digest(__file__), graph["checkpointSha256"]
    )
    if original is not None and xyz is not None and len(xyz):
        frame = Frame(photo, roof, g, xyz, original, weights)
        result = {
            **fix_layer(frame, graph),
            "reviewCrests": fix_layer(frame, graph["reviewCrests"]),
        }
    else:
        result = {
            **graph,
            "offsetGableEdits": [],
            "reviewCrests": {**graph["reviewCrests"], "offsetGableEdits": []},
        }
    return {**result, "version": VERSION, "checkpointSha256": digest(REGISTRATION)}

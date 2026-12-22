"""Continue the two hips of a narrow, obscured roof end to a common junction."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon

from .fieldwork_roof_outline import fits_eave
from .roof_boundary import model_canopies
from .roof_segment_model import face_data

VERSION = "canopy-triangle-v1"
SOURCE = "Triangular roof end inferred beneath foliage"


@dataclass
class End:
    ridge: str
    hips: tuple
    corners: tuple
    tip: tuple
    junction: tuple

    def in_chip(self, origin, factor):
        def point(p):
            return tuple((np.asarray(p) - origin) * factor)

        return End(
            self.ridge,
            self.hips,
            tuple(map(point, self.corners)),
            point(self.tip),
            point(self.junction),
        )


def roof_ends(graph, roof, g):
    """Find a terminal hip pair at one straight eave, pointing into the same wing."""
    at = defaultdict(list)
    for edge in graph["lines"]:
        if len(edge["points"]) != 2:
            continue
        a, b = map(tuple, edge["points"])
        at[a].append((edge, b))
        at[b].append((edge, a))
    rim = roof.boundary
    for tip, incident in at.items():
        if len(incident) != 3:
            continue
        ridges = [(q, p) for q, p in incident if q["kind"] == "ridge"]
        hips = [(q, p) for q, p in incident if q["kind"] == "hip"]
        if len(ridges) != 1 or len(hips) != 2:
            continue
        ridge, junction = ridges[0]
        if len(at[junction]) < 3 or rim.distance(Point(junction)) * g < 0.45:
            continue
        corners = tuple(p for _, p in hips)
        end = LineString(corners)
        width = end.length
        if not 0.65 <= width * g <= 2.4 or not rim.buffer(0.025 / g).covers(end):
            continue
        if not any(q["kind"] == "valley" for q, _ in at[junction]):
            continue
        a, b = np.asarray(corners)
        center = (a + b) / 2
        reach = np.asarray(junction) - center
        run = np.asarray(junction) - tip
        length = np.linalg.norm(run)
        # A true ridge on the body of a building can also terminate in two hips.
        # Require a narrow return whose base lies across from this exact end.
        if not 0.65 * width <= length <= min(4.5 / g, 3.5 * width):
            continue
        if abs(reach @ (b - a)) > 0.36 * width**2 or run @ reach <= 0:
            continue
        if not roof.buffer(0.0005 / g).covers(Polygon([a, b, junction])):
            continue
        yield End(ridge["id"], tuple(q["id"] for q, _ in hips), corners, tip, junction)


def canopy_evidence(photo, roof, g, end, crowns):
    """Require a crown at this eave, or textured foliage contiguous with its outer side."""
    rim = LineString(end.corners)
    vicinity = rim.buffer(0.65 / g)
    for crown in crowns:
        if (
            crown.intersection(vicinity).area * g**2 >= 0.20
            and crown.difference(roof).area * g**2 >= 0.20
        ):
            return "mapped crown at the eave"
    # The wider band can nominate an end. An independent registered aerial must
    # then corroborate the missing crease before an exposed ridge can be removed.
    nearby = rim.buffer(1.2 / g)
    x0, y0, x1, y1 = nearby.bounds
    box = (
        max(0, int(np.floor(x0))),
        max(0, int(np.floor(y0))),
        min(photo.width, int(np.ceil(x1)) + 1),
        min(photo.height, int(np.ceil(y1)) + 1),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    # Keep interpolated display pixels and the scene's painted overlays out of this test.
    rgb = np.asarray(photo.crop(box).convert("RGB"), dtype=float)
    yy, xx = np.mgrid[box[1] : box[3], box[0] : box[2]]
    red, green, blue = rgb.transpose(2, 0, 1)
    leaf = (green - np.maximum(red, blue) >= 9) & (green > 1.10 * np.maximum(red, blue))
    inside = contains_xy(roof, xx, yy)
    # A green roof continuous with a lawn is weak evidence of a crown.
    interior = inside & contains_xy(vicinity, xx, yy)
    if interior.any() and np.mean(leaf[interior]) > 0.75:
        return None
    for band, reason in ((vicinity, "textured foliage at the eave"), (nearby, "nearby foliage")):
        exterior = contains_xy(band, xx, yy) & ~inside
        evidence = green[leaf & exterior]
        if len(evidence) >= max(4, 0.18 / g**2, 0.20 * exterior.sum()):
            if np.ptp(np.quantile(evidence, [0.1, 0.9])) >= 14:
                return reason
    return None


def visible_crest(photo, g, end):
    """Veto a stable tonal break or raised bright seam along the alleged ridge."""
    a, b = np.array([end.tip, end.junction])
    direction = b - a
    length = np.linalg.norm(direction)
    normal = direction[::-1] * [-1, 1] / length
    width = np.linalg.norm(np.subtract(*end.corners))
    offset = min(0.25 * width, max(1, 0.22 / g))
    samples = a + np.linspace(0.13, 0.87, max(3, int(length * 0.74)))[:, None] * direction
    xy = np.rint(samples[:, None] + np.array([-1, 0, 1])[None, :, None] * offset * normal).astype(
        int
    )
    x, y = xy.transpose(2, 0, 1)
    if x.min() < 0 or x.max() >= photo.width or y.min() < 0 or y.max() >= photo.height:
        return True
    box = (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))
    rgb = np.asarray(photo.crop(box).convert("RGB"), dtype=float)[y - box[1], x - box[0]]
    # Only unobscured profiles are evidence of an independent crest.
    foliage = rgb[:, :, 1] > 1.10 * np.maximum(rgb[:, :, 0], rgb[:, :, 2]) + 3
    profile = rgb[~foliage.any(axis=1)].mean(axis=2)
    if len(profile) < 3:
        return False
    left, mid, right = profile.T
    jump = left - right
    return bool(
        max(
            np.mean(jump >= 13),
            np.mean(jump <= -13),
            np.mean(mid - np.maximum(left, right) >= 12),
            np.mean(np.minimum(left, right) - mid >= 12),
        )
        >= 0.72
    )


def contract(graph, roof, g, end, evidence):
    """Move the hip junction in every adjoining face and verify the whole planar partition."""
    if any(
        q.get("faceSpans") and end.tip in [tuple(p) for s in q["faceSpans"] for p in s["points"]]
        for q in graph["lines"]
    ):
        return None
    if any(end.tip in map(tuple, s["points"]) for s in graph.get("visibleSeams", [])):
        return None
    faces = []
    for face in graph["roofFaces"]:
        points = list(map(tuple, face["ring"]))
        if end.tip not in points:
            faces.append(face)
            continue
        if face.get("planeGradient") is not None or face.get("holes"):
            return None
        moved = [end.junction if p == end.tip else p for p in points]
        ring = [p for i, p in enumerate(moved) if p != moved[i - 1]]
        if len(ring) < 3:
            return None
        cell = Polygon(ring)
        if not cell.is_valid or cell.area * g**2 < 0.01:
            return None
        faces.append({**face, **face_data(cell, 0, g), "id": face["id"]})
    lines = []
    for line in graph["lines"]:
        if line["id"] == end.ridge:
            continue
        if line["id"] in end.hips:
            points = [list(end.junction) if tuple(p) == end.tip else p for p in line["points"]]
            line = {**line, "points": points, "source": SOURCE, "inferredUnderCanopy": True}
        lines.append(line)
    apexes = []
    seen = set()
    for apex in graph.get("apexes", []):
        p = tuple(apex["point"])
        if p == end.tip:
            p = end.junction
            apex = {**apex, "point": list(p), "inferredUnderCanopy": True}
        if p not in seen:
            apexes.append(apex)
            seen.add(p)
    change = dict(
        removedRidge=end.ridge,
        hips=list(end.hips),
        junction=list(end.junction),
        eaveCorners=[list(p) for p in end.corners],
        evidence=evidence,
    )
    result = {
        **graph,
        "roofFaces": faces,
        "lines": lines,
        "apexes": apexes,
        "canopyCompletion": {
            "version": VERSION,
            "ends": [*graph.get("canopyCompletion", {}).get("ends", []), change],
        },
    }
    return result if fits_eave(result, roof, g) else None


def complete(photo, roof, g, graph, objects=(), optics=None):
    """Leave clear roofs, measured planes and unrelated roof steps alone."""
    if (
        not graph.get("roofFaces")
        or graph.get("heightSource")
        or roof.interiors
        or not roof.is_valid
        or g <= 0
    ):
        return graph
    ends = list(roof_ends(graph, roof, g))
    if not ends:
        return graph
    crowns = model_canopies(objects)
    used = set()
    chips = None
    for end in ends:
        if used.intersection((end.tip, end.junction)):
            continue
        evidence = canopy_evidence(photo, roof, g, end, crowns)
        if not evidence or visible_crest(photo, g, end):
            continue
        if optics is not None and chips is None:
            chips = optics() if callable(optics) else optics
        if chips:
            native = end.in_chip(chips["origin"], chips["factor"])
            if any(
                visible_crest(im, g / chips["factor"], native)
                for im in [chips["image"], *chips["views"]]
            ):
                continue
        if evidence == "nearby foliage":
            if not chips or not chips["views"]:
                continue
            evidence = "foliage near the eave; two registered aerials show no independent crest"
        result = contract(graph, roof, g, end, evidence)
        if result is not None:
            graph = result
            used.update((end.tip, end.junction))
    return graph


def for_scene(root, scene, photo, roof, g, graph, *, sparse=False):
    def registered_views():
        from .query_small_eaves import blind

        optics = {}
        try:
            blind(root, scene, photo, roof, g, stepped=True, optics=optics)
        except OSError:
            return {}
        return optics

    resolve = complete_field if sparse else complete
    return resolve(photo, roof, g, graph, scene.get("objects", []), registered_views)


def connect_field(graph, roof, g, end):
    """Attach a missing triangle to a supported crease in the sparse line drawing."""
    tip, junction = end.tip, Point(end.junction)
    original = LineString([tip, end.junction])
    early_hips = [LineString([p, tip]) for p in end.corners]
    changes = set()
    anchors = []
    for q in graph["lines"]:
        line = LineString(q["points"])
        if q.get("reviewOnly") or line.length == 0:
            continue
        if q["kind"] == "ridge" and line.hausdorff_distance(original) * g <= 0.30:
            changes.add(q["id"])
        elif q["kind"] == "hip" and any(line.hausdorff_distance(h) * g <= 0.30 for h in early_hips):
            changes.add(q["id"])
        elif line.distance(junction) * g <= 0.60:
            anchors.append((line.distance(junction), q["id"], line))
    if not anchors:
        return None
    _, anchor_id, anchor = min(anchors, key=lambda r: (r[0], r[1]))
    apex = anchor.interpolate(anchor.project(junction))
    corners = [Point(p) for p in end.corners]
    triangle = Polygon([*end.corners, apex.coords[0]])
    if not triangle.is_valid or not roof.buffer(0.0005 / g).covers(triangle):
        return None
    # Do not cut a confirmed step or draw over an existing side of another face.
    interior = triangle.buffer(-0.06 / g)
    proposed = [LineString([apex, p]) for p in corners]
    for q in graph["lines"]:
        if q["id"] in changes:
            continue
        line = LineString(q["points"])
        if q["kind"] == "hip" and any(line.hausdorff_distance(h) * g <= 0.30 for h in proposed):
            changes.add(q["id"])
            continue
        if line.intersection(interior).length * g > 0.16:
            return None
        for h in proposed:
            shared = line.intersection(h.buffer(0.15 / g))
            if shared.difference(apex.buffer(0.25 / g)).length * g > 0.45:
                return None
    new_hips = [
        dict(
            id=f"canopy-{end.ridge}-{i + 1}",
            kind="hip",
            source=SOURCE,
            inferredUnderCanopy=True,
            points=[list(p.coords[0]), list(apex.coords[0])],
        )
        for i, p in enumerate(corners)
    ]
    removed = [q for q in graph["lines"] if q["id"] in changes]
    if anchor_id in changes:
        return None
    lines = [q for q in graph["lines"] if q["id"] not in changes] + new_hips
    record = dict(
        junction=list(apex.coords[0]),
        connectedTo=anchor_id,
        removedRidge=next((q["id"] for q in removed if q["kind"] == "ridge"), None),
        hips=[q["id"] for q in new_hips],
        eaveCorners=[list(p) for p in end.corners],
    )
    return lines, record


def continue_hips(roof, g, graph, crowns):
    """Continue a pair of visible hips across a mapped crown to the same eave."""
    if not crowns:
        return graph
    at = defaultdict(list)
    for q in graph["lines"]:
        if q["kind"] == "hip" and not q.get("reviewOnly") and len(q["points"]) == 2:
            a, b = map(tuple, q["points"])
            at[a].append((q["id"], b))
            at[b].append((q["id"], a))
    corners = list(roof.exterior.coords)
    replacements, records = {}, []
    pairs = ((p, pair) for p, incident in at.items() for pair in combinations(incident, 2))
    for apex, arms in pairs:
        if roof.boundary.distance(Point(apex)) * g < 0.8:
            continue
        rays = np.asarray([p for _, p in arms]) - apex
        lengths = np.linalg.norm(rays, axis=1)
        if min(lengths) * g < 0.75:
            continue
        unit = rays / lengths[:, None]
        if abs(unit[0] @ unit[1]) > 0.89:
            continue
        choices = []
        for a, b in pairwise(corners):
            if np.linalg.norm(np.subtract(a, b)) * g < 1.0:
                continue
            for targets in ((a, b), (b, a)):
                spans = np.asarray(targets) - apex
                axial = np.einsum("ij,ij->i", spans, unit)
                lateral = np.linalg.norm(spans - axial[:, None] * unit, axis=1)
                gaps = (axial - lengths) * g
                if min(gaps) < -0.04 or max(gaps) < 0.35 or max(gaps) > 4.5:
                    continue
                if (
                    np.any(axial > 2.5 * lengths)
                    or np.any(lateral * g > 0.24)
                    or np.any(lateral > 0.09 * axial)
                ):
                    continue
                if not roof.buffer(0.0005 / g).covers(Polygon([apex, *targets])):
                    continue
                eligible = True
                for (_, old), target, gap in zip(arms, targets, gaps, strict=True):
                    bridge = LineString([old, target])
                    if gap <= 0.08 and bridge.length * g <= 0.10:
                        continue
                    if not any(
                        c.buffer(0.15 / g).intersection(bridge).length >= 0.65 * bridge.length
                        for c in crowns
                    ):
                        eligible = False
                        break
                if eligible:
                    choices.append(targets)
        if len(choices) != 1:
            continue
        targets = choices[0]
        ids = [q for q, _ in arms]
        if any(
            q in replacements and replacements[q][1] != t for q, t in zip(ids, targets, strict=True)
        ):
            continue
        bridges = [
            LineString([old, t]) for (_, old), t in zip(arms, targets, strict=True) if old != t
        ]
        # A supported intersecting line signals another pitch or a roof step.
        also = [LineString(q["points"]) for q in graph["lines"] if q["id"] not in ids]
        if any(
            not br.intersection(other).difference(Point(br.coords[-1]).buffer(0.04 / g)).is_empty
            for br in bridges
            for other in also
        ):
            continue
        if all(
            old == target or uid in replacements
            for (uid, old), target in zip(arms, targets, strict=True)
        ):
            continue
        for (uid, old), target in zip(arms, targets, strict=True):
            if old != target:
                replacements[uid] = (old, target)
        records.append(
            dict(
                hips=ids,
                junction=list(apex),
                eaveCorners=[list(t) for t in targets],
                evidence="two visible hips continue through a mapped crown to the same eave",
                removedRidge=None,
            )
        )
    if not records:
        return graph
    lines = []
    for q in graph["lines"]:
        if q["id"] in replacements:
            old, target = replacements[q["id"]]
            q = {
                **q,
                "points": [list(target) if tuple(p) == old else p for p in q["points"]],
                "inferredUnderCanopy": True,
                "source": SOURCE,
            }
        lines.append(q)
    return {**graph, "lines": lines, "canopyCompletion": {"version": VERSION, "ends": records}}


def complete_field(photo, roof, g, graph, objects=(), optics=None):
    """Use the whole eave to recover a missing end in the aerial line detector."""
    if (
        g <= 0
        or graph.get("heightSource")
        or roof.interiors
        or not roof.is_valid
        or not graph.get("lines")
        or graph.get("canopyCompletion")
    ):
        return graph
    graph = continue_hips(roof, g, graph, model_canopies(objects))
    rim = np.array(roof.exterior.coords)
    widths = np.linalg.norm(np.diff(rim, axis=0), axis=1) * g
    if not np.any((widths >= 0.65) & (widths <= 2.4)):
        return graph
    from .connected_pitch_geometry import connected_layout, drawing

    layout = connected_layout(roof, g, 0.07)
    if layout is None:
        return graph
    geometry = drawing(layout, g, roof)
    if geometry is None:
        return graph
    resolved = complete(photo, roof, g, geometry, objects, optics)
    decisions = {r["removedRidge"]: r for r in resolved.get("canopyCompletion", {}).get("ends", [])}
    records = list(graph.get("canopyCompletion", {}).get("ends", []))
    for end in roof_ends(geometry, roof, g):
        if end.ridge not in decisions:
            continue
        result = connect_field(graph, roof, g, end)
        if result is not None:
            lines, record = result
            graph = {
                **graph,
                "added": graph.get("added", 0) + len(lines) - len(graph["lines"]),
                "lines": lines,
            }
            records.append({**record, "evidence": decisions[end.ridge]["evidence"]})
    if records:
        return {**graph, "canopyCompletion": {"version": VERSION, "ends": records}}
    return graph

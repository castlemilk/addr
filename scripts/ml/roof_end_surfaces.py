"""Distinguish a single-plane attached cover from a hipped end on registered aerials."""

import hashlib
from functools import cache

import numpy as np
from shapely import difference, normalize, union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from . import canopy_roof_ends as pitched
from . import roof_cover_optics as optics_model
from .fieldwork_roof_outline import fits_eave
from .roof_segment_model import face_data

VERSION = "single-plane-attachments-v2"


def projections(roof, g):
    """Four corners between two setbacks, along an otherwise continuous wall."""
    if roof.geom_type != "Polygon" or roof.is_empty or not roof.is_valid or g <= 0:
        return
    rim = np.array(orient(roof.simplify(1e-6, preserve_topology=True), sign=1).exterior.coords[:-1])
    if not 8 <= len(rim) <= 128:
        return
    edges = np.roll(rim, -1, axis=0) - rim
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) < 1e-6:
        return
    u = edges / lengths[:, None]
    prev = np.roll(u, 1, axis=0)
    turns = prev[:, 0] * u[:, 1] - prev[:, 1] * u[:, 0]
    for i in np.flatnonzero(turns < -0.88):
        a, b, c, d = np.arange(i, i + 4) % len(rim)
        if min(turns[b], turns[c]) < 0.88 or turns[d] > -0.88:
            continue
        if u[a] @ u[c] > -0.94 or prev[a] @ u[d] < 0.93 or u[b] @ u[d] < 0.93:
            continue
        corners = rim[[a, b, c, d]].round(6)
        width = np.linalg.norm(corners[0] - corners[3]) * g
        depth = lengths[[a, c]] * g
        if not (0.75 <= width <= 5 and 0.9 <= min(depth) <= max(depth) <= 6):
            continue
        if abs(lengths[b] * g - width) > 0.28 * width or np.ptp(depth) > 0.25 * depth.mean():
            continue
        panel = Polygon(corners)
        if (
            panel.is_valid
            and panel.area < 0.24 * roof.area
            and roof.buffer(0.0005 / g).covers(panel)
        ):
            yield corners


def visible_hip(image, corners, g):
    """Look along plausible hip lines inside the sheet, excluding the gutter and trim."""
    a, b, c, d = corners
    near, far = (a + d) / 2, (b + c) / 2
    panel = Polygon(corners).buffer(-max(0.14 / g, 1))
    for share in (0.35, 0.65, 1.0):
        junction = far + share * (near - far)
        for corner in (b, c):
            direction = junction - corner
            length = np.linalg.norm(direction)
            offset = direction[::-1] * [-1, 1] / length * max(1, 0.14 / g)
            spine = corner + np.linspace(0.14, 0.94, max(4, round(length)))[:, None] * direction
            profiles = np.rint(
                spine[:, None] + np.array([-1, 0, 1])[None, :, None] * offset
            ).astype(int)
            _, indices = np.unique(profiles[:, 1], axis=0, return_index=True)
            profiles = profiles[indices]
            pixels = [p for p in profiles if all(panel.covers(Point(v)) for v in p)]
            if len(pixels) < 4:
                continue
            x, y = np.array(pixels).transpose(2, 0, 1)
            crop = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
            rgb = np.asarray(image.crop(crop).convert("RGB"), dtype=float)
            left, mid, right = rgb[y - crop[1], x - crop[0]].mean(axis=2).T
            contrast = [
                left - right,
                right - left,
                mid - np.maximum(left, right),
                np.minimum(left, right) - mid,
            ]
            if any(np.mean(signal >= 12) >= 0.7 for signal in contrast):
                return True
    return False


def appearance(image, corners, g):
    """Measure the sheet away from the gutter and compare its two free sides with the exterior."""
    if (corners.min(axis=0) < 0).any() or (corners.max(axis=0) >= image.size).any():
        return None
    a, b, c, d = corners
    width = min(np.linalg.norm(a - d), np.linalg.norm(b - c))
    depth = min(np.linalg.norm(a - b), np.linalg.norm(c - d))
    if width < 7 or depth < 8:
        return None
    us = np.linspace(0.22, 0.78, max(5, min(37, round(width * 0.56))))
    ts = np.linspace(0.18, 0.82, max(6, min(45, round(depth * 0.64))))[:, None, None]
    steps = np.r_[[-0.16, 0.18], us, [0.82, 1.16]][None, :, None]
    xy = (1 - ts) * ((1 - steps) * b + steps * c) + ts * ((1 - steps) * a + steps * d)
    x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
    if x.min() < 0 or y.min() < 0 or x.max() >= image.width or y.max() >= image.height:
        return None
    crop = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
    rgb = np.asarray(image.crop(crop).convert("RGB"), dtype=float)[y - crop[1], x - crop[0]]
    inner = rgb[:, 2:-2]
    gray = inner.mean(axis=2)
    red, green, blue = inner.transpose(2, 0, 1)
    visible = (gray > 45) & (gray < 233) & (green <= 1.1 * np.maximum(red, blue) + 3)
    if visible.mean() < 0.90:
        return None
    # One strong side alone can be a neighbouring wall or a strip of lawn.
    sides = np.median(np.linalg.norm(rgb[:, [0, -2]] - rgb[:, [1, -1]], axis=2), axis=0)
    lo, hi = np.quantile(gray[visible], [0.1, 0.9])
    center = np.median(gray, axis=0)
    # Catch a thin bright or dark longitudinal seam even if an image-wide
    # percentile misses it, and reject contrasting pitched or stepped planes.
    seam = np.max(abs(center[1:-1] - (center[2:] + center[:-2]) / 2))
    halves = abs(np.median(center[: len(center) // 2]) - np.median(center[-(len(center) // 2) :]))
    if min(sides) < 19 or hi - lo > 22 or seam > 7 or halves > 8 or visible_hip(image, corners, g):
        return None
    return dict(
        nativeWidthPx=round(float(width), 1),
        interiorSpread=round(float(hi - lo), 1),
        sideContrast=[round(float(v), 1) for v in sides],
        pixelSizeM=round(g, 4),
        sampleDigest=hashlib.sha256(rgb.astype("uint8").tobytes()).hexdigest(),
    )


def paired_observations(images, corners, g, *, strict_only=False):
    strict = [appearance(im, corners, g) for im in images]
    if all(strict):
        return strict if len({o["sampleDigest"] for o in strict}) >= 2 else None
    if strict_only:
        return None
    measured = [optics_model.observe(im, corners, g) for im in images]
    if not all(measured):
        return None
    observations, sheets = zip(*measured, strict=True)
    if len({o["sampleDigest"] for o in observations}) < 2:
        return None
    edges = np.array([o["edgeContrast"] for o in observations]).min(axis=0) >= 18
    if not edges[1] or not (edges[0] or edges[2]):
        return None
    clean = [optics_model.clear_core(o) for o in observations]
    anchor = next((i for i, ok in enumerate(clean) if ok and strict[i]), None)
    for i, obs in enumerate(observations):
        if clean[i] and not visible_hip(images[i], corners, g):
            obs["evidence"] = "visible end and side"
            continue
        if anchor is None:
            return None
        if (
            all(edges)
            and obs["usableShare"] >= 0.95
            and obs["interiorSpread"] <= 32
            and obs["stripeContrast"] <= 6
            and obs["halfContrast"] <= 8
            and not visible_hip(images[i], corners, g)
        ):
            obs["evidence"] = "three visible edges and a clear second capture"
            continue
        shadow = optics_model.edge_shadow(sheets[i], sheets[anchor], g)
        if shadow is None:
            return None
        obs["evidence"] = "edge shadow clears in the other capture"
        obs["shadeEdge"] = shadow
    return list(observations)


def supported_covers(roof, g, optics, *, strict_only=False):
    candidates = list(projections(roof, g))
    if not candidates:
        return
    captures = optics()
    if not captures or not captures.get("views"):
        return
    k = captures["factor"]
    for corners in candidates:
        chip = (corners - captures["origin"]) * k
        evidence = paired_observations(
            [captures["image"], *captures["views"]], chip, g / k, strict_only=strict_only
        )
        if evidence is None:
            continue
        panel = Polygon(corners)
        uid = hashlib.sha256(normalize(panel).wkb).hexdigest()[:16]
        yield (
            panel,
            dict(
                id="cover-" + uid,
                form="likely-single-plane",
                status="inferred",
                version=VERSION,
                ring=corners.tolist(),
                join=corners[[0, 3]].tolist(),
                areaM2=round(panel.area * g * g, 3),
                observations=evidence,
            ),
        )


def outside_panel(face, panel, g):
    rest = difference(face, panel, grid_size=1e-6)
    if rest.geom_type == "MultiPolygon":
        # Faces and eaves can be stored at different decimal precision. Only
        # discard slivers confined to the same half-millimetre perimeter tolerance.
        main_part, *slivers = sorted(rest.geoms, key=lambda p: p.area, reverse=True)
        rim = panel.boundary.buffer(0.0005 / g)
        if sum(p.area for p in slivers) * g * g > 0.0005 or not all(rim.covers(p) for p in slivers):
            return None
        rest = main_part
    if not rest.is_empty and (rest.geom_type != "Polygon" or not rest.is_valid):
        return None
    return rest


def clip_exterior_faces(graph, owners, hit, panel, mark, roof, g):
    """Keep the original face on each side of any fold which continues past the cover."""
    faces = []
    for f in graph["roofFaces"]:
        if f["id"] not in hit:
            faces.append(f)
            continue
        rest = outside_panel(owners[f["id"]], panel, g)
        if rest is None:
            return None
        if rest.area * g * g > 0.0005:
            faces.append({**f, **face_data(rest, 0, g), "id": f["id"]})
    faces.append({**face_data(panel, 0, g), "id": mark["id"], "form": mark["form"]})
    lines = []
    for q in graph["lines"]:
        line = LineString(q["points"])
        if line.disjoint(panel):
            lines.append(q)
            continue
        keep = line.difference(panel)
        if keep.length * g < 0.0005:
            continue
        if keep.equals(line):
            lines.append(q)
            continue
        spans = q.get("faceSpans")
        if keep.geom_type != "LineString" or (spans is not None and len(spans) != 1):
            return None
        points = [list(p) for p in keep.coords]
        clipped = {**q, "points": points}
        if spans:
            clipped["faceSpans"] = [{**spans[0], "points": points}]
        lines.append(clipped)
    apexes = [a for a in graph.get("apexes", []) if not panel.covers(Point(a["point"]))]
    result = {**graph, "lines": lines, "roofFaces": faces, "apexes": apexes}
    return result if fits_eave(result, roof, g) else None


def partition(graph, panel, mark, roof, g):
    """Isolate the cover and preserve the crease graph outside the affected patch."""
    owners = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    hit = {i for i, f in owners.items() if panel.intersection(f).area * g * g > 0.0005}
    if not hit:
        return None
    patch = union_all([owners[i] for i in hit], grid_size=1e-6)
    if not patch.buffer(0.0005 / g).covers(panel):
        return None
    # Merging across a continuation would erase the part of a real fold on the main roof.
    for q in graph["lines"]:
        if q.get("inferredUnderCanopy"):
            continue
        for span in q.get("faceSpans", [q]):
            neighbors = set(span.get("faces", []))
            if (
                len(neighbors) == 2
                and neighbors <= hit
                and LineString(span["points"]).difference(panel).length * g >= 0.0005
            ):
                return clip_exterior_faces(graph, owners, hit, panel, mark, roof, g)
    rest = outside_panel(patch, panel, g)
    if rest is None:
        return None
    # Merging several faces deep into the main roof would erase independent folds.
    if len(hit) > 1 and rest.area > 0.75 * panel.area:
        return None
    main = max(sorted(hit), key=lambda i: owners[i].difference(panel).area)
    faces = [f for f in graph["roofFaces"] if f["id"] not in hit]
    if not rest.is_empty:
        parent = next(f for f in graph["roofFaces"] if f["id"] == main)
        faces.append({**parent, **face_data(rest, 0, g), "id": main})
    faces.append({**face_data(panel, 0, g), "id": mark["id"], "form": mark["form"]})
    lines, lost = [], []
    for q in graph["lines"]:
        parts = q.get("faceSpans", [q])
        if not any(set(s.get("faces", [])) & hit for s in parts):
            lines.append(q)
            continue
        if len(parts) != 1 or len(parts[0].get("faces", [])) != 2:
            return None
        neighbors = parts[0]["faces"]
        if (
            set(neighbors) <= hit
            or rest.is_empty
            and LineString(mark["join"]).buffer(0.002 / g).covers(LineString(q["points"]))
        ):
            lost.append(q)
            continue
        if rest.is_empty:
            return None
        pair = [main if i in hit else i for i in neighbors]
        lines.append(
            {
                **q,
                **(
                    {"faceSpans": [{**parts[0], "faces": pair}]}
                    if "faceSpans" in q
                    else {"faces": pair}
                ),
            }
        )
    removed_nodes = {tuple(p) for q in lost for p in q["points"]}
    crest_nodes = {tuple(p) for q in lines if q["kind"] == "ridge" for p in q["points"]}
    apexes = [
        q
        for q in graph.get("apexes", [])
        if not panel.covers(Point(q["point"]))
        and (tuple(q["point"]) not in removed_nodes or tuple(q["point"]) in crest_nodes)
    ]
    out = {**graph, "lines": lines, "roofFaces": faces, "apexes": apexes}
    return out if fits_eave(out, roof, g) else None


def apply_cover(graph, panel, mark, roof, g):
    interior = panel.buffer(-0.01 / g)
    existing = graph.get("canopyCompletion", {})
    replaced = [
        e
        for e in existing.get("ends", [])
        if all(panel.buffer(0.025 / g).covers(Point(p)) for p in e["eaveCorners"])
    ]
    others = [m for m in graph.get("roofAttachments", []) if m["id"] != mark["id"]]
    if (
        len(others) < len(graph.get("roofAttachments", []))
        and not replaced
        and not any(LineString(q["points"]).intersects(interior) for q in graph["lines"])
    ):
        return graph
    if graph.get("roofFaces"):
        result = partition(graph, panel, mark, roof, g)
        if result is None:
            return graph
    else:
        synthetic = {i for e in replaced for i in e["hips"]}
        lines = []
        for q in graph["lines"]:
            line = LineString(q["points"])
            if q["id"] in synthetic:
                continue
            if line.intersects(interior):
                keep = line.difference(panel)
                if keep.length * g < 0.05:
                    continue
                if keep.geom_type != "LineString":
                    return graph
                q = {**q, "points": list(map(list, keep.coords))}
            lines.append(q)
        result = {
            **graph,
            "lines": lines,
            "apexes": [a for a in graph.get("apexes", []) if not panel.covers(Point(a["point"]))],
        }
        if "added" in result:
            result["added"] += len(lines) - len(graph["lines"])
        if "reviewCount" in result:
            result["reviewCount"] = sum(bool(q.get("reviewOnly")) for q in lines)
    if any(
        LineString(q["points"]).intersects(interior)
        for q in [*result["lines"], *result.get("visibleSeams", [])]
    ):
        return graph
    result["roofAttachments"] = [*others, mark]
    if replaced:
        remaining = [e for e in existing["ends"] if e not in replaced]
        if remaining:
            result["canopyCompletion"] = {**existing, "ends": remaining}
        else:
            result.pop("canopyCompletion", None)
    return result


def resolve(photo, roof, g, graph, objects=(), optics=None, *, sparse=False):
    @cache
    def captures():
        return optics() if callable(optics) else optics

    predict = pitched.complete_field if sparse else pitched.complete
    out = predict(photo, roof, g, graph, objects, captures)
    if not graph.get("heightSource"):
        for panel, mark in supported_covers(roof, g, captures):
            out = apply_cover(out, panel, mark, roof, g)
    return out


def for_scene(root, scene, photo, roof, g, graph, *, sparse=False):
    from .query_small_eaves import blind

    def captures():
        optics = {}
        try:
            blind(root, scene, photo, roof, g, stepped=True, optics=optics)
        except OSError:
            return {}
        return optics

    return resolve(photo, roof, g, graph, scene.get("objects", []), captures, sparse=sparse)

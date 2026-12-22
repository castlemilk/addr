"""Check a proposed 2D fold graph against observed lines on the signed aerial."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, Polygon, box

from .experiments.roof_benchmark.roof_graph_review import junctions
from .roof_topology import SUPPORT_RULES, _line_supported_length, _segment_explained
from .scene_roof_network import KINDS, SHA, grid

REVIEWS = Path(__file__).parent / "data/fold-reviews"
VERSION = "native-fold-audit-v1"


def observed_segments(photo, roof, gsd):
    """Detect first, without seeing any proposed lines. Return segments in a local metric grid."""
    x, y, right, bottom = roof.bounds
    pad = max(4, math.ceil(1.5 / gsd))
    origin = np.array([max(0, math.floor(x) - pad), max(0, math.floor(y) - pad)])
    crop = photo.crop((*origin, min(photo.width, math.ceil(right) + pad), min(photo.height, math.ceil(bottom) + pad)))
    gray = np.asarray(crop.convert("L"))
    # An inset excludes gutters, holes and the edge against the ground. Short observed
    # segments can still support part of a fold, including the small wings of a stepped roof.
    interior = roof.buffer(-max(0.75, 0.2 / gsd))
    if interior.is_empty or min(gray.shape) < 10:
        return origin, []
    boundaries = []
    for ring in (roof.exterior, *roof.interiors):
        coords = (np.asarray(ring.coords) - origin) * gsd
        boundaries.extend(np.stack([coords[:-1], coords[1:]], axis=1))
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    observed = []
    for segment in [] if found is None else found.reshape(-1, 2, 2):
        raw = LineString(segment + origin)
        if raw.length * gsd < 0.65:
            continue
        clipped = interior.intersection(raw)
        pieces = clipped.geoms if clipped.geom_type in ("MultiLineString", "GeometryCollection") else [clipped]
        for piece in pieces:
            if piece.geom_type != "LineString" or piece.length * gsd < 0.65:
                continue
            points = (np.array([piece.coords[0], piece.coords[-1]]) - origin) * gsd
            length = np.linalg.norm(points[1] - points[0])
            obs = {"points": points, "length": length, "tangent": (points[1] - points[0]) / length}
            obs["alongEave"] = _segment_explained(obs, boundaries, 0.70, np.cos(np.radians(15)))
            observed.append(obs)
    return origin, observed


def measure(lines, observations, origin, gsd):
    """A length counts once even when two sides of the same cap tile are detected."""
    edges, members, per_line = [], defaultdict(list), []
    total = covered = 0.0
    for row in lines:
        points = np.asarray(row["points"], dtype=float)
        edge = (points - origin) * gsd
        length = float(np.linalg.norm(edge[1] - edge[0]))
        overlap = _line_supported_length(edge, observations, SUPPORT_RULES)
        edges.append(edge)
        total += length
        covered += overlap
        weak = length >= 2.0 and overlap < length * 0.25
        strong = length >= 1.4 and overlap >= length * 0.5
        per_line.append({"id": row["id"], "lengthM": round(length, 2), "supportedM": round(overlap, 2)})
        for p in points:
            members[tuple(np.round(p, 4))].append((row["id"], weak, strong))
    # Strong long seams the graph does not explain are review leads. These can also
    # be roof furniture or a change of level, so they never acquire a fold type here.
    unexplained = []
    cosine = np.cos(np.radians(SUPPORT_RULES["line_angle_deg"]))
    for seg in sorted(observations, key=lambda s: -s["length"]):
        if seg["length"] < 2.5 or len(unexplained) >= 6:
            break
        if not seg["alongEave"] and not _segment_explained(seg, edges + unexplained, SUPPORT_RULES["line_distance_m"], cosine):
            unexplained.append(seg["points"])
    # Flag a specific contradictory junction. A dim image, one weak gable, or an
    # unexplained feature on the far side of a large roof is insufficient.
    junctions = []
    for p, arms in members.items():
        weak = [name for name, weak, _ in arms if weak]
        if len(weak) < 3 or not any(strong for _, _, strong in arms):
            continue
        node = Point((np.asarray(p) - origin) * gsd)
        if any(LineString(s).distance(node) <= 2.0 for s in unexplained):
            junctions.append({"point": list(p), "weakLines": weak})
    return {"version": VERSION, "measuredM": round(total, 2), "supportedM": round(covered, 2),
            "supportedShare": round(covered / total, 4) if total else None,
            "lines": per_line, "weakJunctions": junctions, "observedSegments": len(observations),
            "unexplained": [np.round(segment / gsd + origin, 2).tolist() for segment in unexplained],
            "needsRetrace": bool(junctions)}


def outline_digest(obj):
    return hashlib.sha256(json.dumps([obj["ring"], obj.get("holes") or []], separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_review(file, scene, obj, roof):
    packet = json.loads(file.read_bytes())
    expected = {"schema": "aerial-fold-review-v1", "author": "agent", "sceneId": scene["id"],
                "objectId": obj["id"], "imageSha256": scene["image_sha256"], "modelSignature": scene["model_signature"],
                "outlineSha256": outline_digest(obj), "coordinateFrame": "signed-crop-pixels"}
    if not isinstance(packet, dict) or any(packet.get(k) != v for k, v in expected.items()):
        raise ValueError("The review does not match this roof, outline or capture")
    x, y, w, h = packet["crop"]
    if not all(type(v) is int for v in (x, y, w, h)):
        raise ValueError("The review requires a native pixel crop")
    frame = box(x, y, x + w, y + h)
    if min(w, h) <= 0 or not box(0, 0, scene["image_width"], scene["image_height"]).covers(frame) or not frame.covers(roof):
        raise ValueError("The review crop is outside the registered frame")
    sources = packet["sources"]
    if not isinstance(sources, list) or not sources or not all(
        isinstance(s, dict) and isinstance(s.get("provider"), str) and s["provider"]
        and isinstance(s.get("url"), str) and s["url"].startswith("https://")
        and isinstance(s.get("sha256"), str) and SHA.fullmatch(s["sha256"]) for s in sources
    ):
        raise ValueError("Missing source attribution")
    paths, lines, seams, ids = [], [], [], set()
    rows = [(r, False) for r in packet["lines"]] + [(r, True) for r in packet.get("visibleSeams", [])]
    for row, untyped in rows:
        points = np.asarray(row["points"], dtype=float)
        if ((not untyped and row["kind"] not in KINDS) or not row["id"] or row["id"] in ids
                or points.shape != (2, 2) or not np.isfinite(points).all()):
            raise ValueError("Invalid reviewed line")
        path = LineString(points + [x, y])
        if path.length < 0.5 or not roof.buffer(0.01).covers(path) or any(
            path.crosses(p) or path.intersection(p).length > 0.01 for p in paths
        ):
            raise ValueError("A reviewed line crosses a fold or leaves the roof")
        ids.add(row["id"])
        paths.append(path)
        edge = {"id": row["id"], "points": list(map(list, path.coords))}
        if untyped:
            seams.append(edge)
        else:
            lines.append({**edge, "kind": row["kind"]})
    if not lines or not isinstance(packet["humanChecks"], list) or not all(isinstance(s, str) for s in packet["humanChecks"]):
        raise ValueError("Incomplete review")
    return lines, seams, packet["humanChecks"], packet["sources"]


def assess(scene, obj, photo, result, review_dir=REVIEWS):
    before = result.get("before") or []
    if not before:
        return result
    gsd = grid(scene)[1]
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    origin, observations = observed_segments(photo, roof, gsd)
    earlier = measure(before, observations, origin, gsd)
    fit = measure(result["revised"], observations, origin, gsd) if result.get("revised") else earlier
    out = {**result, "foldAudit": fit}
    file = review_dir / scene["id"] / (obj["id"] + ".json")
    if not file.is_file():
        return out
    try:
        lines, seams, checks, sources = read_review(file, scene, obj, roof)
        review = measure(lines, observations, origin, gsd)
        # Removing weak lines alone can raise a percentage. A replacement must
        # also explain more actual metres on the same image than both predecessors.
        for baseline in (earlier, fit):
            if (review["supportedShare"] < baseline["supportedShare"] + 0.10
                    or review["supportedM"] < baseline["supportedM"] + 1.0):
                raise ValueError("The replacement lacks additional visible seam support")
    except (KeyError, ValueError, TypeError, OSError, GEOSException):
        return {**out, "reviewStatus": "needs_recheck"}
    return {**out, "status": "image_reviewed", "revised": lines, "junctions": [j["point"] for j in junctions(lines, gsd)],
            "hipCandidates": [], "hipAlternatives": [], "foldAudit": review, "beforeAudit": earlier,
            "fitAudit": fit, "humanChecks": checks, "visibleSeams": seams,
            "reviewSources": [{"provider": s["provider"], "url": s["url"]} for s in sources]}

"""Roof observations from registered source imagery, grouped and compared with mapped footprints."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass

from shapely import STRtree
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union

from . import property_register as reg
from . import property_register_canopy as canopy
from .scene_confidence import geographic
from .tiles import WORLD_SPAN_M, lonlat_to_tile_xy, tile_xy_to_lonlat


@dataclass(frozen=True)
class Roof:
    key: str
    scene: str
    shape: Polygon
    resolution: float
    score: float
    complete: bool
    graph: bool = False


def overlap(a, b):
    return a.intersection(b).area / a.union(b).area


def roof_graph(obj, scene, outline):
    """Retain an original model graph only if its faces register to the detected roof."""
    graph = obj.get("roof_annotation") or {}
    vertices = graph.get("vertices") or []
    faces = graph.get("faces") or []
    if not vertices or not faces:
        return None
    if any(
        len(v) < 2
        or not all(
            isinstance(n, (int, float)) and math.isfinite(n) and abs(n) < 10000 for n in v[:2]
        )
        for v in vertices
    ):
        return None
    if any(
        len(set(face)) < 3 or any(type(i) is not int or not 0 <= i < len(vertices) for i in face)
        for face in faces
    ):
        return None
    centre = scene["centroid"]
    x, y = lonlat_to_tile_xy(centre["lon"], centre["lat"], 0)
    scale = WORLD_SPAN_M * math.cos(math.radians(centre["lat"]))
    points = [tile_xy_to_lonlat(x + v[0] / scale, y - v[1] / scale, 0) for v in vertices]
    polygons = [Polygon([points[i] for i in face]) for face in faces]
    if any(not p.is_valid or p.area <= 0 for p in polygons):
        return None
    surface = unary_union(polygons)
    if overlap(surface, outline) < 0.75 or sum(p.area for p in polygons) > 1.05 * surface.area:
        return None
    borders = defaultdict(int)
    for face in faces:
        for a, b in zip(face, [*face[1:], face[0]], strict=True):
            borders[tuple(sorted((a, b)))] += 1
    edges = []
    face_borders = None
    for e in graph.get("edges", []):
        if e.get("kind") in ("ridge", "hip", "valley"):
            a, b = e.get("a"), e.get("b")
            if (
                type(a) is not int
                or type(b) is not int
                or not 0 <= a < len(vertices)
                or not 0 <= b < len(vertices)
                or vertices[a][:2] == vertices[b][:2]
            ):
                return None
            if borders[tuple(sorted((a, b)))] != 2:
                # Faces can subdivide an edge or store separate vertex IDs along one physical join.
                if face_borders is None:
                    face_borders = [
                        Polygon([vertices[i][:2] for i in f]).boundary.buffer(0.02) for f in faces
                    ]
                line = LineString((vertices[a][:2], vertices[b][:2]))
                if sum(p.intersection(line).length >= 0.98 * line.length for p in face_borders) < 2:
                    return None
            edges.append(e)
    return {"vertices": points, "faces": faces, "edges": edges}


def shared_units(props, polygon, intersections):
    """One continuous roof over disjoint, separately named unit lots of the same numbered site."""
    units = []
    for i, share, _ in intersections:
        if len(props.titles[i]) != 1:
            continue
        pid = props.titles[i][0]
        if pid in props.vertical or len(props.names[pid]) != 1:
            continue
        name = next(iter(props.names[pid]))
        if name[-1]:
            units.append((i, share, name))
    if (
        len(units) < 2
        or len({name[:-1] for _, _, name in units}) != 1
        or len({name for _, _, name in units}) != len(units)
    ):
        return []
    children = {i for i, _, _ in units}
    if any(
        share > 0.1
        and i not in children
        and not any(props.enclosing_context(child, i) for child in children)
        for i, share, _ in intersections
    ):
        return []
    pieces = [props.shapes[i].intersection(polygon) for i in children]
    covered = unary_union(pieces).area
    if covered < 0.90 * polygon.area or sum(g.area for g in pieces) - covered > 0.01 * polygon.area:
        return []
    return [(i, share) for i, share, _ in units]


def record_shared(db, props, geometry, links, *, mapped=None, aerial=None):
    for i, share in shared_units(props, geometry, links):
        db.execute(
            "INSERT INTO shared_roof(surface,mapped,aerial,share) VALUES(?,?,?,?)",
            (i, mapped, aerial, share),
        )


def commercial_row(mapped, aerial, plots):
    """Find separately bounded lots physically under the same pair of roof outlines."""
    if overlap(mapped, aerial) < 0.65:
        return []
    common = mapped.intersection(aerial)
    covered = [(i, lot, common.intersection(lot)) for i, lot in plots]
    covered = [(i, lot, part) for i, lot, part in covered if part.area >= 0.6 * lot.area]
    # Overlapping titles cannot demonstrate that a roof crosses separate lots.
    distinct = [
        (i, lot, part)
        for i, lot, part in covered
        if all(
            j == i or part.intersection(other).area <= 0.02 * min(part.area, other.area)
            for j, _, other in covered
        )
    ]
    if len(distinct) < 2 or unary_union([p for _, _, p in distinct]).area < 0.5 * max(
        mapped.area, aerial.area
    ):
        return []
    return [
        (
            i,
            lot.intersection(mapped).area / mapped.area,
            lot.intersection(aerial).area / aerial.area,
        )
        for i, lot, _ in distinct
    ]


def index_commercial_rows(db, props, footprints, footprint_ids):
    sites = [r[0] for r in db.execute("SELECT surface FROM site_zone WHERE context='commercial'")]
    tree = STRtree([props.shapes[i] for i in sites])
    sources = [
        (key, shape(json.loads(raw)), res, score)
        for key, raw, res, score in db.execute("""SELECT a.id,a.geometry,i.resolution,a.score
        FROM aerial a JOIN imagery i ON i.scene=a.scene WHERE a.complete AND a.score>=.65""")
    ]
    air = STRtree([r[1] for r in sources])
    mapped_tree = STRtree(footprints)
    for idx, m in enumerate(footprints):
        nearby = (sites[int(j)] for j in tree.query(m, predicate="intersects"))
        plots = [(i, props.shapes[i]) for i in nearby]
        if len(plots) < 2:
            continue
        eligible = [
            sources[int(j)]
            for j in air.query(m, predicate="intersects")
            if overlap(m, sources[int(j)][1]) >= 0.65
        ]
        if not eligible:
            continue
        key, a, _, _ = min(eligible, key=lambda row: (row[2], -row[3], row[0]))
        if any(overlap(a, r[1]) < 0.65 for r in eligible) or any(
            int(j) != idx and overlap(a, footprints[int(j)]) >= 0.65
            for j in mapped_tree.query(a, predicate="intersects")
        ):
            continue
        for surface, ms_share, air_share in commercial_row(m, a, plots):
            db.executemany(
                "INSERT INTO shared_roof VALUES (?,?,?,?,'commercial_row')",
                [(surface, footprint_ids[idx], None, ms_share), (surface, None, key, air_share)],
            )


def observations(db, props, root, district):
    """Keep source-only SAM predictions, independently of human reviews and the benchmark."""
    links, tree_scans, scenes = defaultdict(list), [], {}
    for scene, frame, resolution in canopy.registered_frames(root):
        if not frame.intersects(district):
            continue
        tree_scans.extend(canopy.registered_scans(root, [(scene, frame, resolution)]))
        if (scene.get("scans", {}).get("building") or {}).get("status") != "complete":
            continue
        sid = scene["id"]
        scenes[sid] = (frame, resolution)
        w, h = scene["image_width"], scene["image_height"]
        db.execute(
            "INSERT INTO imagery VALUES (?,?,?,?,?,?,?)",
            (
                sid,
                scene["image_sha256"],
                scene["model_signature"],
                reg.pack(list(frame.exterior.coords)[:4]),
                w,
                h,
                resolution,
            ),
        )
        db.executemany(
            "INSERT INTO completed_scan VALUES(?,?)",
            (
                (sid, kind)
                for kind, scan in scene["scans"].items()
                if scan.get("status") == "complete"
            ),
        )
        owned = set(scene["owned_object_ids"]) if "owned_object_ids" in scene else None
        for obj in scene["objects"]:
            if (
                obj.get("kind") != "building"
                or obj.get("status") in ("superseded", "rejected")
                or obj.get("source") != "sam3-text-onnx"
            ):
                continue
            oid = obj["id"]
            if owned is not None and oid not in owned:
                continue
            ring = obj.get("ring")
            if not ring or len(ring) < 3:
                continue
            g = geographic(obj, scene)
            if not g.is_valid or g.is_empty or not g.area or not g.intersects(district):
                continue
            complete = not obj.get("clipped_by_frame") and all(
                2 < x < w - 2 and 2 < y < h - 2 for x, y in ring
            )
            key = f"{sid}/{oid}"
            score = float(obj.get("score") or 0)
            graph = roof_graph(obj, scene, g) if complete and score >= 0.65 else None
            roof = Roof(key, sid, g, resolution, score, bool(complete), bool(graph))
            db.execute(
                "INSERT INTO aerial VALUES (?,?,?,?,?,?)",
                (key, sid, oid, reg.pack(g.__geo_interface__), int(complete), roof.score),
            )
            if graph is not None:
                db.execute(
                    "INSERT INTO roof_graph VALUES (?,?,?,?)",
                    (
                        key,
                        obj.get("roof_type"),
                        int(obj.get("roof_form_uncertain", True)),
                        reg.pack(graph),
                    ),
                )
            hits = list(reg.property_intersections(props, g))
            if complete and roof.score >= 0.65:
                record_shared(db, props, g, hits, aerial=key)
            for i, share, strong in hits:
                # A roof predominantly over the plot is site evidence even when an individual unit is unresolved.
                if share >= 0.5:
                    links[i].append((roof, share, strong))
                    db.execute(
                        "INSERT INTO aerial_site VALUES (?,?,?,?)", (i, key, share, int(strong))
                    )
    canopy.index_canopy(db, props, root, tree_scans)
    return links, scenes


def groups(roofs):
    """Preserve separate predictions from one capture and group repeated views of the same outline."""
    grouped = []
    for roof in sorted(roofs, key=lambda r: (r.resolution, -r.score, r.key)):
        for group in grouped:
            # Requiring agreement with each member prevents chains from joining adjoining buildings.
            if all(r.scene != roof.scene and overlap(roof.shape, r.shape) >= 0.65 for r in group):
                group.append(roof)
                break
        else:
            grouped.append([roof])
    return grouped


def assess_roof(ms, aerial, shared, fully_observed):
    """Judge a single address-specific candidate separately from physical site observations."""
    mapped = [k for k, _, strong in ms if strong]
    photographed = [r for r, _, strong in aerial if strong and r.complete and r.score >= 0.65]
    if shared:
        return "site_only", None, None, None
    if not fully_observed:
        return "incomplete", None, None, None
    clusters = groups(photographed)
    if len(mapped) > 1:
        return "several", None, None, None
    if mapped and clusters:
        key, footprint = mapped[0]
        paired = [
            group for group in clusters if any(overlap(footprint, r.shape) >= 0.5 for r in group)
        ]
        if len(paired) == 1 and all(
            group is paired[0]
            or all(
                r.shape.area <= footprint.area * 0.25
                and r.shape.intersection(footprint).area <= 0.05 * r.shape.area
                for r in group
            )
            for group in clusters
        ):
            eligible = [r for r in paired[0] if overlap(footprint, r.shape) >= 0.5]
            best = min(eligible, key=lambda r: (r.resolution, -r.score, r.key))
            iou = overlap(footprint, best.shape)
            return "both_sources", key, best.key, iou
        if len(clusters) > 1:
            return "several", None, None, None
        iou, best = max(
            ((overlap(footprint, r.shape), r) for r in clusters[0]), key=lambda pair: pair[0]
        )
        return "disagree", key, best.key, iou
    if mapped:
        return "mapped_only", mapped[0][0], None, None
    if clusters:
        if len(clusters) > 1:
            return "several", None, None, None
        return "aerial_only", None, clusters[0][0].key, None
    return "no_single_candidate", None, None, None


def matched_buildings(mapped, aerial):
    """Inventory physical buildings without assigning any one of them to a particular tenant."""
    strong = [item for item, _, ok in mapped if ok]
    photographs = [r for r, _, ok in aerial if ok and r.complete and r.score >= 0.65]
    proposals = defaultdict(list)
    for r in photographs:
        pairs = [(key, overlap(poly, r.shape)) for key, poly in strong]
        matches = [(key, iou) for key, iou in pairs if iou >= 0.65]
        if len(matches) == 1:
            key, iou = matches[0]
            proposals[key].append((r, iou))
    for key, items in proposals.items():
        if len(groups([r for r, _ in items])) == 1:
            best, agreement = min(
                items, key=lambda item: (item[0].resolution, -item[0].score, item[0].key)
            )
            yield key, best.key, agreement


def frame_coverage(property_shape, candidates):
    choices = []
    for sid, frame, resolution in candidates:
        covered = (
            1.0
            if frame.covers(property_shape)
            else min(0.999999999, property_shape.intersection(frame).area / property_shape.area)
        )
        if covered:
            choices.append(
                (
                    covered,
                    -resolution,
                    -frame.centroid.distance(property_shape.centroid),
                    sid,
                    frame,
                )
            )
    if not choices:
        return 0, 0, None
    single, _, _, scene, _ = max(choices, key=lambda c: c[:4])
    if single == 1 or len(choices) == 1:
        return single, single, scene
    combined = unary_union([c[-1] for c in choices])
    whole = (
        1.0
        if combined.covers(property_shape)
        else min(0.999999999, combined.intersection(property_shape).area / property_shape.area)
    )
    return whole, single, scene


def index_sites(db, props, properties, ms_links, ms_shapes, aerial, frames):
    ids = list(frames)
    tree = STRtree([frames[s][0] for s in ids])
    used = set(props.surface_of[p] for p in properties if p in props.surface_of)
    shared = {
        i: (ms, air)
        for i, ms, air in db.execute(
            "SELECT surface,max(mapped IS NOT NULL),max(aerial IS NOT NULL) FROM shared_roof GROUP BY surface"
        )
    }
    for i in sorted(used):
        g = props.shapes[i]
        possible = (ids[int(j)] for j in tree.query(g, predicate="intersects"))
        whole, coverage, sid = frame_coverage(g, ((s, *frames[s]) for s in possible))
        mapped = [((fid, ms_shapes[fid]), share, strong) for fid, share, strong in ms_links[i]]
        shared_ms, shared_air = shared.get(i, (0, 0))
        has_ms = shared_ms or any(share >= 0.5 for _, share, _ in mapped)
        has_aerial = shared_air or bool(aerial[i])
        group_shared = (
            bool(shared_ms or shared_air)
            or len(props.titles[i]) > 1
            or any(len(props.names[p]) > 1 or p in props.vertical for p in props.titles[i])
        )
        decision, ms_key, air_key, iou = assess_roof(mapped, aerial[i], group_shared, whole == 1)
        db.execute(
            "INSERT INTO site VALUES (?,?,?,?,?,?,?,?,?,?)",
            (i, int(has_ms), int(has_aerial), whole, sid, decision, ms_key, air_key, iou, coverage),
        )
        db.executemany(
            "INSERT INTO site_building VALUES (?,?,?,?)",
            ((i, *row) for row in matched_buildings(mapped, aerial[i])),
        )
        if decision == "both_sources":
            main = next(r for r, _, _ in aerial[i] if r.key == air_key)
            alternatives = [
                (r, overlap(main.shape, r.shape))
                for r, _, strong in aerial[i]
                if strong and r.graph and overlap(ms_shapes[ms_key], r.shape) >= 0.5
            ]
            compatible = [(r, agreement) for r, agreement in alternatives if agreement >= 0.75]
            if compatible:
                best, agreement = min(
                    compatible,
                    key=lambda pair: (
                        pair[0].key != air_key,
                        pair[0].resolution,
                        -pair[1],
                        pair[0].key,
                    ),
                )
                db.execute("INSERT INTO site_graph VALUES (?,?,?)", (i, best.key, agreement))

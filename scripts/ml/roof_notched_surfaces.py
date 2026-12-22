"""Resolve an unsupported pitched template over a continuous main surface and its attached covers."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely import set_precision, union_all
from shapely.geometry import LineString, Polygon

from . import roof_flat_square as parent
from .roof_local_terraces import predict_head
from .roof_segment_model import face_data

VERSION = "notched-main-faces-v2"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")


def notched(roof, g):
    if roof.geom_type != "Polygon" or roof.is_empty or not roof.is_valid or roof.interiors:
        return False
    rect = parent.rectangularity(roof, g)
    if not 0.65 <= rect < 0.97:
        return False
    p = np.asarray(roof.simplify(0.20 / g).exterior.coords[:-1])
    if not 5 <= len(p) <= 36:
        return False
    a = p - np.roll(p, 1, axis=0)
    b = np.roll(p, -1, axis=0) - p
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return turn.max() > 1e-7 and turn.min() < -1e-7


def parts(graph, roof, g):
    lines = graph.get("lines") or []
    if (
        not lines
        or not notched(roof, g)
        or graph.get("heightSource")
        or graph.get("manual_template")
        or graph.get("geometry_reviewed")
        or graph.get("roof_line_edits")
        or graph.get("roof_geometry_source") == "reviewer-template"
        or graph.get("visibleSeams")
        or graph.get("terraceSteps")
        or graph.get("terraceReview")
        or graph.get("terraceModel", {}).get("evidence") != "aerial"
        or graph.get("singlePlaneModel")
        or graph.get("singlePlaneReview")
    ):
        return None
    if any(
        q.get("source") != "pitched layout for review" or len(q.get("points", [])) != 2
        for q in lines
    ):
        return None
    covers = graph.get("roofAttachments") or []
    if not covers:
        return roof, []
    face_lookup = {f["id"]: f for f in graph.get("roofFaces", [])}
    keep = []
    polygons = []
    for attachment in covers:
        face = face_lookup.get(attachment.get("id"))
        if (
            not face
            or attachment.get("form") != "likely-single-plane"
            or attachment.get("status") != "inferred"
            or not attachment.get("observations")
            or face.get("ring") != attachment.get("ring")
        ):
            return None
        poly = Polygon(face["ring"], face.get("holes", []))
        if not poly.is_valid or poly.is_empty or poly.difference(roof).area * g * g > 0.0005:
            return None
        polygons.append(poly)
        keep.append(face)
    used = union_all(polygons)
    if (
        abs(sum(p.area for p in polygons) - used.area) * g * g > 0.0005
        or used.area > 0.35 * roof.area
    ):
        return None
    main = roof.difference(used)
    if main.geom_type != "Polygon" or not main.is_valid or main.is_empty or main.interiors:
        return None
    if any(LineString(line["points"]).intersection(used).length * g > 0.02 for line in lines):
        return None
    return main, keep


def features(graph, readers, main, cover_faces, g):
    views = [r.with_outline(main) for r in readers] if cover_faces else readers
    paths = np.asarray([q["points"] for q in graph["lines"]], float)
    desc = np.stack([parent.graph_appearance(r, paths) for r in views])
    material = parent.material([parent.photo_patch(r) for r in views])
    border = np.stack([parent.outside_continuity(r) for r in views])
    rect = parent.rectangularity(main, g)
    layout = parent.layout_features(
        np.r_[desc.mean(0), np.ptp(desc, axis=0), rect],
        material,
        np.r_[border.mean(0), np.ptp(border, axis=0)],
    )
    # Individual fixture edges can explain a short segment. Also measure how much of the whole
    # network follows traced pixels, how many proposed folds do, and how its faces divide the light.
    quality = desc[:, [9, 100, 101, 105, 89]].max(axis=0)
    return material, layout, quality


@cache
def registered():
    meta = json.loads(CARD.read_bytes())
    if meta["version"] != VERSION:
        raise ValueError("Wrong notched-surface release")
    file = CARD.with_name(f"{VERSION}.{meta['weightsSha256'][:12]}.npz")
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["weightsSha256"]:
        raise ValueError("Unregistered notched-surface edits")
    parent_card, previous = parent.registered()
    if parent_card["weightsSha256"] != meta["parentWeightsSha256"]:
        raise ValueError("Notched-surface parent weights changed")
    weights = dict(previous)
    with np.load(file, allow_pickle=False) as change:
        for name in ("material", "layout"):
            key = name + "_value"
            idx = change[name + "_leaves"]
            if (
                idx.ndim != 1
                or not np.issubdtype(idx.dtype, np.integer)
                or np.any(idx < 0)
                or np.any(idx >= len(previous[key]))
                or len(set(idx)) != len(idx)
                or np.any(previous[name + "_feature"][idx] >= 0)
                or not np.isfinite(change[name + "_delta"]).all()
                or change[name + "_delta"].shape != idx.shape
                or np.any(abs(change[name + "_delta"]) > meta["editLimit"] + 1.0e-9)
            ):
                raise ValueError("Weight edits must address terminal leaves")
            weights[key] = previous[key].copy()
            weights[key][idx] += change[name + "_delta"]
        weights.update({k: change[k] for k in change.files if k.startswith(("fold_", "surface_"))})
    return meta, weights


def low_slope_support(views):
    from . import roof_terrace_weights

    _, weights = roof_terrace_weights.registered()
    pairs = [(v.features(), v.relief_features()) for v in views]
    pairs = [(form, relief) for form, relief in pairs if form is not None]
    if not pairs:
        return 0.0
    form, relief = zip(*pairs, strict=True)
    p = roof_terrace_weights.probabilities("family", np.stack(form), weights)[:, 0]
    q = roof_terrace_weights.probabilities("relief", np.stack(relief), weights)[:, 1]
    return float((p.mean() + q.mean()) * 0.5)


def observations(graph, readers, roof, g):
    from . import roof_template_evidence as lines
    from .roof_panel_visibility import coverage
    from .roof_surface_appearance import appearance

    pieces = parts(graph, roof, g)
    if not pieces or not readers:
        return None
    main, faces = pieces
    if not lines.open_layout(graph, faces):
        return None
    card, weights = registered()
    parent_card, _ = parent.registered()
    if max(coverage(readers, weights, parent_card["visibility"])) >= 0.50:
        return None
    votes = []
    paths = np.asarray([q["points"] for q in graph["lines"]], float)
    if not np.isfinite(paths).all():
        return None
    # Learn on individual captures and registered pairs. Every available date must agree.
    pairs = ([readers[0], r] for r in readers[1:]) if len(readers) > 1 else [readers]
    for pair in pairs:
        mat, layout, q = features(graph, pair, main, faces, g)
        views = [r.with_outline(main) for r in pair] if faces else pair
        optic = appearance(views)
        if optic is None:
            return None
        x = lines.typed(lines.descriptors(views, paths, g), graph["lines"])
        if not all(np.isfinite(a).all() for a in (mat, layout, q, optic, x)):
            return None
        votes.append(
            dict(
                material=mat,
                layout=layout,
                quality=q,
                low=low_slope_support(views),
                optic=float(predict_head(np.r_[optic, mat][None], weights, "surface")[0]),
                folds=predict_head(x, weights, "fold"),
                native=(x[:, 9] > 0.33) & (x[:, 2] > 0.54),
            )
        )
    return main, faces, votes


def revise(graph, readers, roof, g, *, evidence=None, arm="edited"):
    evidence = observations(graph, readers, roof, g) if evidence is None else evidence
    if not evidence:
        return graph
    main, faces, votes = evidence
    card, weights = registered()
    policy = card["planes"]
    if arm in ("unedited", "recalibrated"):
        weights = parent.registered()[1]
        if arm == "recalibrated":
            policy = next(v["regions"] for v in card["variants"] if v["edit"] == "parent")
    elif arm != "edited":
        raise ValueError("Unknown comparison arm")
    closed = True
    drops = np.ones(len(graph["lines"]), bool)
    scores = []
    for v in votes:
        q = v["quality"]
        low = v["low"]
        optic = v["optic"]
        folds = v["folds"]
        mat = float(predict_head(v["material"][None], weights, "material")[0])
        layout = float(predict_head(v["layout"][None], weights, "layout")[0])
        joint = (mat + layout + 2 * optic + 2 * low) / 6
        pc, overall, form, pk = policy["untraced" if q[4] <= 1 / 17 else "isolated"]["cuts"]
        repeated = (
            not card["ambiguousNativeFoldRequiresRepeat"]
            or q[4] <= 1 / 17
            or (len(readers) >= 2 and optic >= card["repeatedSurfaceMin"])
        )
        closed &= (
            repeated
            and q[2] <= 0.16
            and q[3] <= 0.38
            and optic >= pc
            and joint >= overall
            and low >= form
            and folds.max() <= pk
        )
        rule = next(t for t in card["linePolicy"] if t["low"] <= low < t["high"])
        withdraw = (
            (q[2] <= rule["networkMax"])
            & (optic >= rule["surfaceMin"])
            & (low >= rule["reliefMin"])
            & (folds < rule["cut"])
            & ~v["native"]
        )
        # A surviving photographic crease on a roof classified as multi-plane can continue
        # along its provisional neighbours. Preserve that network when all surface votes reject one plane.
        if max(mat, layout, optic) < card["multiPlaneVeto"] and not withdraw.all():
            withdraw[:] = False
        drops &= withdraw
        scores.append(
            dict(
                material=round(mat, 4),
                layout=round(layout, 4),
                surface=round(optic, 4),
                lowSlopeSupport=round(low, 4),
                combined=round(joint, 4),
                peakFold=round(float(folds.max()), 4),
            )
        )
    if not closed and not drops.any():
        return graph
    prev = graph["lines"]
    decision = "closed-main" if closed else "withheld-lines"
    kept = [] if closed else [line for line, drop in zip(prev, drops, strict=True) if not drop]
    record = dict(
        version=VERSION,
        weightsSha256=card["weightsSha256"],
        decision=decision,
        previousLines=len(prev),
        withdrawn=len(prev) - len(kept),
        captures=len(readers),
        scores=scores,
    )
    # Strip joins, face associations and overlays belonging to the withdrawn template.
    result = dict(
        lines=kept,
        roofFaces=faces,
        roofAttachments=graph.get("roofAttachments", []),
        visibleSeams=[],
        apexes=[],
        terraceSteps=[],
        terraceReview=[],
        terraceModel=graph["terraceModel"],
        version=VERSION,
        source="aerial",
        checkpointSha256=card["weightsSha256"],
        notchedSurfaceModel=record,
    )
    if closed:
        # Quantize topology before serializing. Vertex-wise rounding can leave a zero-width spike where a cover touches the eave.
        surface = set_precision(main, 1.0e-6)
        if surface.geom_type != "Polygon" or surface.is_empty:
            return graph
        f = dict(face_data(surface, 0, g), form="single roof surface")
        if faces:
            f["id"] = "main-surface"
        result.update(
            roofFaces=[f, *faces],
            status="Inferred from aerial",
            layout="Continuous main roof surface",
            faceAudit=dict(
                status="segmented" if faces else "single surface",
                openFolds=0,
                uncertainBoundaries=0,
                openTerraceSteps=0,
            ),
        )
    else:
        result.update(
            status="Needs review",
            layout="Unresolved main roof",
            faceAudit=dict(
                status="needs review",
                openFolds=len(kept),
                uncertainBoundaries=1,
                openTerraceSteps=0,
            ),
        )
    # Standalone replay of an archived drawing and the normal router use the same branch.
    if "roofForm" in graph:
        family, branch = route(result, graph["roofForm"]["family"])
        result["roofForm"] = {**graph["roofForm"], "family": family, "branch": branch}
    return result


def route(result, family):
    if result["notchedSurfaceModel"]["decision"] == "withheld-lines":
        return "unresolved", "main roof under review"
    return (
        "low-slope" if family == "low-slope" else "unresolved",
        "continuous main surface" if result.get("roofAttachments") else "single continuous surface",
    )

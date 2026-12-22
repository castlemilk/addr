"""Select a roof family from its aerial and eave before constructing any pitched faces."""

from functools import cache

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon, box

from . import roof_terrace_steps as steps
from . import roof_terrace_weights as model
from .fieldwork_roof_outline import fits_eave
from .roof_terrace_evidence import RoofImage


def envelope_ok(graph, roof, g):
    if graph.get("faceAudit", {}).get("status") != "needs review":
        return fits_eave(graph, roof, g)
    cover = roof.buffer(0.0005 / g)
    return (
        all(
            cover.covers(LineString(q["points"]))
            for q in graph["lines"] + graph.get("visibleSeams", []) + graph.get("terraceSteps", [])
        )
        and all(cover.covers(Polygon(f["ring"], f.get("holes", []))) for f in graph["roofFaces"])
        and all(cover.covers(Point(q["point"])) for q in graph.get("apexes", []))
    )


def partial_drawing(base, reader, card, weights, low_risk):
    lines = base["lines"]
    if lines:
        paths = np.array([[q["points"][0], q["points"][-1]] for q in lines], float)
        x = reader.fold_features((paths - reader.origin) * reader.scale)
        scores = model.probabilities("fold", x, weights)[:, 1]
    else:
        scores = []
    kept = []
    for row, score in zip(lines, scores, strict=True):
        if (
            score >= card["fold"]["foldCut"]
            and score * (1 - low_risk) >= card["relief"]["localFoldCut"]
        ):
            q = {k: v for k, v in row.items() if k not in ("faces", "faceSpans")}
            kept.append({**q, "aerialSupport": round(float(score), 3)})
    attachments = base.get("roofAttachments", [])
    cover_ids = {a["id"] for a in attachments}
    return dict(
        lines=kept,
        roofFaces=[f for f in base.get("roofFaces", []) if f["id"] in cover_ids],
        visibleSeams=[],
        apexes=[],
        roofAttachments=attachments,
        terraceSteps=[],
        faceAudit=dict(status="needs review", openFolds=0, uncertainBoundaries=0),
        status="partial_trace" if kept else "no_supported_lines",
        source="aerial",
        layout="Image-supported folds",
    )


def step_readers(primary, photo, roof, g, optics):
    captures = optics() if callable(optics) else optics
    if not captures or not captures.get("views"):
        return [primary]
    scale, origin = captures["factor"], np.asarray(captures["origin"])
    if not np.isfinite(scale) or scale <= 0:
        return [primary]
    native = affine_transform(roof, [scale, 0, 0, scale, *(-origin * scale)])
    images = [captures["image"], *captures["views"]]
    if any(not box(0, 0, p.width, p.height).covers(native) for p in images):
        return [primary]
    readers = []
    for im in images:
        if scale == 1 and not origin.any() and im is photo:
            view = primary
        else:
            view = RoofImage(im, native, g / scale)
            view.origin = origin + view.origin / scale
            view.scale *= scale
        if not any(np.array_equal(r.rgb, view.rgb) for r in readers):
            readers.append(view)
    return readers


def draw(
    photo,
    roof,
    g,
    pitched,
    *,
    optics=None,
    measured=None,
    include_local_steps=True,
    surface=None,
    include_notched=True,
    include_rims=None,
    include_intersections=True,
    include_valley_roles=True,
    include_wing_spans=False,
    source_photo=None,
    lock_eave=False,
):
    """The pitched builder is lazy. Surveyed geometry, when supplied, has priority."""
    if measured is not None and measured.get("heightSource"):
        return measured
    card, weights = model.registered()
    reader = None
    if (
        np.isfinite(g)
        and 0.025 <= g <= 0.45
        and roof.geom_type == "Polygon"
        and roof.is_valid
        and not roof.is_empty
        and 15 <= roof.area * g * g <= 2500
        and box(0, 0, photo.width, photo.height).covers(roof)
    ):
        reader = RoofImage(photo, roof, g)
    x = reader.features() if reader is not None else None
    support = None
    if x is None:
        # There is insufficient imagery to decide geometry. Measured and edited
        # drawings are handled by their own data paths.
        result = dict(
            lines=[],
            roofFaces=[],
            apexes=[],
            visibleSeams=[],
            terraceSteps=[],
            source="aerial",
            faceAudit=dict(status="needs review", openFolds=0, uncertainBoundaries=0),
            status="Roof form unresolved",
            layout="Insufficient aerial detail",
        )
        family, branch, confidence = "unresolved", "insufficient imagery", {}
    else:
        views = step_readers(reader, photo, roof, g, optics)
        forms, reliefs = [x], [reader.relief_features()]
        for view in views[1:]:
            extra = view.features()
            if extra is not None:
                forms.append(extra)
                reliefs.append(view.relief_features())
        probabilities = model.probabilities("family", np.stack(forms), weights).mean(axis=0)
        support = float(model.probabilities("relief", np.stack(reliefs), weights)[:, 1].mean())
        low, mixed, pitch = probabilities
        confidence = {
            k: round(float(v), 4) for k, v in zip(card["families"], probabilities, strict=True)
        }
        if low >= card["relief"]["familyCut"] and support >= card["relief"]["reliefCut"]:
            family, branch = "low-slope", "terrace surfaces"
            faces, marks, review = steps.partition(views, roof, g, card, weights)
            result = dict(
                lines=[],
                apexes=[],
                visibleSeams=[],
                roofFaces=faces,
                terraceSteps=marks,
                terraceReview=review,
                layout="Low-slope terraces" if len(faces) > 1 else "Low-slope roof",
                status="Inferred from aerial",
                source="aerial",
                faceAudit=dict(
                    status="segmented" if len(faces) > 1 else "single_region",
                    uncertainBoundaries=0,
                    openFolds=0,
                ),
            )
        elif pitch >= max(low, mixed):
            family, branch = "pitched", "pitched faces"
            result = pitched()
        else:
            family, branch = ("mixed" if mixed > low else "unresolved"), "image-supported folds"
            base = pitched()
            if base.get("heightSource"):
                return base
            result = partial_drawing(base, reader, card, weights, float(low * support))
    if result.get("heightSource"):
        return result
    if include_local_steps and x is not None:
        from . import roof_aerial_terraces, roof_flat_square, roof_notched_surfaces
        from .roof_local_terraces import revise

        grid = surface() if callable(surface) else surface
        result = revise(result, family, views, roof, g, surface=grid)
        if result.get("terraceModel", {}).get("evidence") == "aerial":
            result = roof_aerial_terraces.revise(result, family, views, roof, g)
            result = roof_flat_square.revise(result, views, roof, g)
            if include_notched:
                result = roof_notched_surfaces.revise(result, views, roof, g)
            if include_notched and include_rims is not False:
                from . import roof_terrace_rims as rims

                if rims.eligible(result) and (include_rims or rims.registered()[0]["automatic"]):
                    parts = rims.observations_for_graph(result, views, roof, g)
                    result = rims.apply(result, family, roof, g, parts)
            if result.get("notchedSurfaceModel"):
                family, branch = roof_notched_surfaces.route(result, family)
            elif result.get("singlePlaneModel"):
                # A single surface can also be a sloping shed roof. Its pitch remains unmeasured.
                if family != "low-slope":
                    family = "unresolved"
                branch = "single continuous surface"
            elif result.get("singlePlaneReview"):
                family, branch = "unresolved", "panel-covered surface"
            elif result["terraceModel"].get("singleSurface"):
                branch = "single continuous surface"
    if x is not None and family != "low-slope" and result.get("lines"):
        from .roof_valley_contacts import revise as check_valley_contacts

        result = check_valley_contacts(result, views, roof, g)
    if (
        x is not None
        and include_intersections
        and include_notched
        and include_local_steps
        and include_rims is not False
    ):
        from .intersecting_pitch_valleys import revise as check_intersections

        result = check_intersections(result, family, views, roof, g, source_photo)
        if family == "low-slope" and result.get("intersectingPitchModel", {}).get("added"):
            family, branch = "unresolved", "image-supported folds"
    drawing = {
        **result,
        "version": result.get("version", model.VERSION),
        "checkpointSha256": result.get("checkpointSha256", card["weightsSha256"]),
        "roofForm": dict(
            family=family,
            branch=branch,
            scores=confidence,
            lowReliefSupport=None if support is None else round(support, 4),
            model=model.VERSION,
            weightsSha256=card["weightsSha256"],
            releaseSha256=card["releaseSha256"],
        ),
    }
    if x is not None and include_intersections and include_notched and include_local_steps and include_rims is not False:
        from . import (
            pitched_wing_routing,
            roof_crest_contacts,
            roof_eave_keypoints,
            roof_junction_returns,
        )

        drawing = pitched_wing_routing.revise(drawing, photo, roof, g, views)
        marks = roof_eave_keypoints.locate(photo, roof, g)
        drawing = roof_eave_keypoints.fit(drawing, roof, g, marks, locked=lock_eave)
        drawing = roof_crest_contacts.revise(drawing, roof, g, views)
        drawing = roof_junction_returns.revise(drawing, roof, g, views, image=photo)
        if include_valley_roles:
            from . import aerial_valley_roles

            drawing = aerial_valley_roles.revise(drawing, roof, g, views)
            if include_wing_spans:
                if include_wing_spans == "paired-valleys":
                    from .paired_valley_junctions import revise as resolve_wing
                elif include_wing_spans == "valley-planes":
                    from .valley_plane_context import revise as resolve_wing
                elif include_wing_spans == "colour-spans":
                    from .valley_colour_spans import revise as resolve_wing
                elif include_wing_spans == "colour":
                    from .colour_edge_junctions import revise as resolve_wing
                elif include_wing_spans == "junctions":
                    from .wing_junction_choice import revise as resolve_wing
                else:
                    from .wing_valley_spans import revise as resolve_wing
                drawing = resolve_wing(drawing, roof, g, views)
        return drawing
    return drawing


def for_scene(root, scene, photo, roof, g, graph, *, sparse=False, lock_eave=False, include_wing_spans=False):
    from . import roof_cover_registration, scene_registered_aerials
    from .scene_measured_valleys import read_surface

    @cache
    def captures():
        return scene_registered_aerials.for_scene(root, scene, photo, roof, g)

    def pitched():
        initial = graph() if callable(graph) else graph
        return roof_cover_registration.resolve(
            photo,
            roof,
            g,
            initial,
            scene.get("objects", []),
            captures,
            sparse=not initial.get("roofFaces") if sparse is None else sparse,
        )

    def registered_surface():
        # A capture gets its saved photograph digest after initial drawing.
        if not scene.get("id") or not scene.get("image_sha256"):
            return None
        return read_surface(root / "data" / "scenes" / scene["id"], scene["image_sha256"])

    return draw(
        photo,
        roof,
        g,
        pitched,
        optics=captures,
        measured=None if callable(graph) else graph,
        surface=registered_surface,
        source_photo=scene.get("image_sha256"),
        lock_eave=lock_eave,
        include_wing_spans=include_wing_spans,
    )


def scene_layers(root, scene, obj, photo, predict, compose):
    """Create the same source-conditioned layers for a batch capture and the scene viewer."""
    from .scene_roof_network import grid

    machine_flat = (
        obj.get("roof_type") == "flat"
        and (obj.get("roof_form_evidence") or {}).get("decision") == "flat"
        and not obj.get("geometry_reviewed")
    )
    if (
        obj.get("kind") != "building"
        or obj.get("clipped_by_frame")
        or obj.get("manual_template")
        or obj.get("status") in ("rejected", "superseded")
        or obj.get("structure_kind") == "shade-sail"
        or obj.get("roof_line_edits")
        or obj.get("roof_geometry_source") == "reviewer-template"
        or (obj.get("roof_type") == "flat" and not machine_flat)
    ):
        return None
    if photo.size != (
        scene.get("image_width", photo.width),
        scene.get("image_height", photo.height),
    ):
        raise ValueError("Source dimensions differ from the registered frame")
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    if (
        roof.is_empty
        or not roof.is_valid
        or not box(1, 1, photo.width - 1, photo.height - 1).contains_properly(roof)
    ):
        return None
    g = grid(scene)[1]

    @cache
    def layers():
        original = predict()
        if original is None:
            # The earlier flat hypothesis has no pitched graph. Conflicting
            # photographic evidence goes to review, without generating creases.
            original = dict(
                lines=[],
                visibleSeams=[],
                roofFaces=[],
                apexes=[],
                status="no_supported_lines",
                checkpointSha256=model.registered()[0]["weightsSha256"],
            )
            return original, dict(strategy="image", lines=[], added=0)
        return original, compose(scene, obj, photo, original)

    def primary():
        original, combined = layers()
        return combined if combined["strategy"] == "augmented" else original

    resolved = for_scene(root, scene, photo, roof, g, primary, sparse=None, lock_eave=bool(obj.get("geometry_reviewed")))
    family = resolved.get("roofForm", {}).get("family")
    if (
        family in ("low-slope", "mixed", "unresolved")
        or resolved.get("wingJunctionRouting")
        or resolved.get("junctionReturns")
        or resolved.get("aerialValleyRoles", {}).get("changes")
        or resolved.get("wingValleySpans", {}).get("changes")
        or resolved.get("wingJunctionChoice", {}).get("changes")
        or resolved.get("eaveKeypoints", {}).get("applied")
        or resolved.get("roofForm", {}).get("branch") == "single continuous surface"
    ):
        drawing = dict(
            version=model.VERSION,
            checkpointSha256=resolved["checkpointSha256"],
            strategy="image",
            lines=resolved["lines"],
            added=0,
        )
        return resolved, drawing
    original, combined = layers()
    if combined["strategy"] == "augmented":
        if resolved.get("intersectingPitchModel"):
            original = {
                **original,
                "visibleSeams": resolved.get("visibleSeams", []),
                "intersectingPitchModel": resolved["intersectingPitchModel"],
            }
        original = {
            **original,
            **{
                k: resolved[k]
                for k in (
                    "canopyCompletion",
                    "roofAttachments",
                    "roofForm",
                    "terraceSteps",
                    "terraceReview",
                    "terraceModel",
                    "eaveKeypoints",
                    "aerialValleyRoles",
                )
                if k in resolved
            },
        }
        return original, resolved
    if combined["strategy"] == "image":
        combined = {**combined, "lines": resolved["lines"]}
    return resolved, combined

"""Get a source-verified optical proposal for a selected saved roof, including newly captured roofs."""

import argparse
import hashlib
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from . import scene_roof_network as network
from .fold_retrace import FoldModelUnavailable, scene_prediction
from .roof_network_portfolio import recipe_hash
from .scene_fold_evidence import assess
from .scene_fold_model import compose, trace_trial_drawing


def cache_identity(scene, raw, recipe):
    return {"version": network.VERSION, "recipe": recipe, "scene": scene["id"],
            "signature": scene["model_signature"], "image": scene["image_sha256"],
            "snapshotSha256": hashlib.sha256(raw).hexdigest()}


def parallel_valley_checks(photo, roof, g, trace):
    from .roof_line_continuity import Aerial, overlap, separated

    result = {"automatic": [], "review": []}
    aerial = None
    for key, layer in (("automatic", trace), ("review", trace["reviewCrests"])):
        valleys = [row for row in layer["lines"] if row["kind"] == "valley"]
        for a, b in combinations(valleys, 2):
            band = overlap(np.asarray(a["points"]), np.asarray(b["points"]), g)
            if band is None:
                continue
            if aerial is None:
                aerial = Aerial(photo, roof, g)
            if separated(aerial, band, layer["lines"], "valley"):
                continue
            left, right, normal = band
            result[key].append({
                "lines": [a["id"], b["id"]],
                "point": ((left[2] + right[2]) / 2).round(4).tolist(),
                "gapM": round(float(abs((left - right) @ normal).mean() * g), 3),
            })
    return result


def place_valleys(photo, roof, g):
    from . import roof_valley_outlets, roof_valley_placement

    graph = roof_valley_placement.predict(photo, roof, g)
    return roof_valley_outlets.apply(photo, roof, g, graph, original=photo)


def query(root, scene_id, object_id, version, *, include_review=True, fieldwork_outline=False, wing_spans=False, specialist=True, experimental_valleys=False, trace_valleys=False, direct_valleys=False, direct_crests=False, detailed_crests=False, wing_ridges=False, continuous_folds=False, recover_valleys=False, distinct_folds=False, endpoint_folds=False, consensus_folds=False, guarded_folds=False, single_axes=False, stepped_ridges=False, weighted_valleys=False, gable_junctions=False, placed_valleys=False, aerial_valleys=False, seam_valleys=False, automatic_roof=False, roof_faces=False, face_release=False, wing_axes=False, wing_release=False, guarded_wings=False, learned_endpoints=False, checked_endpoints=False, full_valleys=False, protected_valleys=False, edge_junction_valleys=False, coverage_valleys=False, missing_valleys=False, wide_missing_valleys=False, roof_geometry=False, supported_joins=False, crease_roles=False, valley_face_cuts=False, valley_quality=False, joint_roof=False, crest_repair=False, bend_valleys=False, protected_bends=False, simple_gables=False, gable_length=False, continuous_valleys=False, junction_completion=False, fold_refinement=False, roof_shapes=False, checked_shapes=False, wing_channels=False, confirmed_channels=False, aerial_branches=False, native_valleys=False, filter_valleys=False, connected_pitches=False, pitch_study=False):
    if sum((experimental_valleys, trace_valleys, direct_valleys, direct_crests, detailed_crests, wing_ridges, continuous_folds, recover_valleys, distinct_folds, endpoint_folds, consensus_folds, guarded_folds, single_axes, stepped_ridges, weighted_valleys, gable_junctions, placed_valleys, aerial_valleys, seam_valleys, automatic_roof, roof_faces, face_release, wing_axes, wing_release, guarded_wings, learned_endpoints, checked_endpoints, full_valleys, protected_valleys, edge_junction_valleys, coverage_valleys, missing_valleys, wide_missing_valleys, roof_geometry, supported_joins, crease_roles, valley_face_cuts, valley_quality, joint_roof, crest_repair, bend_valleys, protected_bends, simple_gables, gable_length, continuous_valleys, junction_completion, fold_refinement, roof_shapes, checked_shapes, wing_channels, confirmed_channels, aerial_branches, native_valleys, filter_valleys, connected_pitches, pitch_study)) > 1:
        raise ValueError("Select one roof model")
    if not network.ID.fullmatch(scene_id) or not network.ID.fullmatch(object_id) or not network.SHA.fullmatch(version):
        raise ValueError("Invalid roof identity")
    directory = root / "scenes" / scene_id
    raw = (directory / "latest.json").read_bytes()
    scene = json.loads(raw)
    if scene["id"] != scene_id or scene["model_signature"] != version:
        raise ValueError("Snapshot has changed")
    obj = next((o for o in scene["objects"] if o["id"] == object_id and o["kind"] == "building"), None)
    if obj is None:
        raise LookupError("Roof unavailable")
    photo = network.read_source(directory, scene)
    if wing_spans and not pitch_study:
        raise ValueError("Wing valleys require the connected pitch drawing")
    if fieldwork_outline:
        if not (connected_pitches or pitch_study):
            raise ValueError("Fieldwork eave fitting needs a connected pitch drawing")
        from .fieldwork_roof_outline import query_if_registered

        conditioned = query_if_registered(root, scene, obj, raw, photo, study=pitch_study, include_wing_spans=wing_spans)
        if conditioned is not None:
            return conditioned
    if direct_valleys or direct_crests or detailed_crests or wing_ridges or continuous_folds or recover_valleys or distinct_folds or endpoint_folds or consensus_folds or guarded_folds or single_axes or stepped_ridges or weighted_valleys or gable_junctions or placed_valleys or aerial_valleys or seam_valleys or automatic_roof or roof_faces or face_release or wing_axes or wing_release or guarded_wings or learned_endpoints or checked_endpoints or full_valleys or protected_valleys or edge_junction_valleys or coverage_valleys or missing_valleys or wide_missing_valleys or roof_geometry or supported_joins or crease_roles or valley_face_cuts or valley_quality or joint_roof or crest_repair or bend_valleys or protected_bends or simple_gables or gable_length or continuous_valleys or junction_completion or fold_refinement or roof_shapes or checked_shapes or wing_channels or confirmed_channels or aerial_branches or native_valleys or filter_valleys or connected_pitches or pitch_study:
        valley_engine = None
        if connected_pitches:
            from . import pitch_outlet_model as valley_engine
        elif pitch_study:
            from . import connected_pitch_study as valley_engine
        elif filter_valleys:
            from . import native_valley_filter as valley_engine
        elif native_valleys:
            from . import native_valley_model as valley_engine
        elif aerial_branches:
            from . import aerial_valley_model as valley_engine
        elif confirmed_channels:
            from . import roof_confirmed_wing_channels as valley_engine
        elif wing_channels:
            from . import roof_wing_layout_model as valley_engine
        elif checked_shapes:
            from . import roof_shape_valley_check as valley_engine
        elif roof_shapes:
            from . import roof_shape_model as valley_engine
        elif fold_refinement:
            from . import roof_fold_release as valley_engine
        elif junction_completion:
            from . import roof_junction_completion as valley_engine
        elif continuous_valleys:
            from . import roof_continuous_valleys as valley_engine
        elif gable_length:
            from . import roof_gable_length as valley_engine
        elif simple_gables:
            from . import roof_simple_valleys as valley_engine
        elif protected_bends:
            from . import roof_bend_valley_guard as valley_engine
        elif bend_valleys:
            from . import roof_bend_valleys as valley_engine
        elif crest_repair:
            from . import roof_crest_repair as valley_engine
        elif joint_roof:
            from . import roof_joint_topology as valley_engine
        elif valley_quality:
            from . import roof_valley_face_quality as valley_engine
        elif valley_face_cuts:
            from . import roof_valley_face_cuts as valley_engine
        elif crease_roles:
            from . import roof_crease_roles as valley_engine
            valley_engine.joined.aerial.registered()
            valley_engine.joined.plane.registered()
        elif supported_joins:
            from . import roof_join_network as valley_engine
            valley_engine.aerial.registered()
            valley_engine.plane.registered()
        elif roof_geometry:
            from .roof_plane_network import predict
        elif wide_missing_valleys:
            from . import missing_valley_wide as valley_engine
        elif missing_valleys:
            from . import missing_valley_release as valley_engine
        elif coverage_valleys:
            from . import valley_edge_coverage as valley_engine
        elif edge_junction_valleys:
            from . import valley_edge_junction as valley_engine
        elif protected_valleys:
            from . import valley_full_line_guard as valley_engine
        elif full_valleys:
            from .valley_full_span import predict
        elif checked_endpoints:
            from .valley_endpoint_guard import predict
        elif learned_endpoints:
            from .valley_endpoint_policy import predict
        elif guarded_wings:
            from .roof_wing_guard import predict
        elif wing_release:
            from .roof_wing_ridges import predict
        elif wing_axes:
            from .roof_wing_release import predict
        elif face_release:
            from .roof_face_release import predict
        elif roof_faces:
            from .roof_segment_model import predict
        elif automatic_roof:
            from .roof_automatic_structure import predict
        elif seam_valleys:
            from .roof_seam_guard import predict
        elif aerial_valleys:
            from .roof_aerial_junctions import predict
        elif placed_valleys:
            predict = place_valleys
        elif gable_junctions:
            from .roof_gable_abutments import predict
        elif weighted_valleys:
            from .roof_valley_weights import predict
        elif stepped_ridges:
            from .roof_stepped_ridges import predict
        elif single_axes:
            from .roof_axis_selection import predict
        elif guarded_folds:
            from .roof_fold_review import predict
        elif consensus_folds:
            from .roof_fold_consensus import predict
        elif endpoint_folds:
            from .roof_fold_endpoints import predict
        elif distinct_folds:
            from .roof_parallel_folds import predict
        elif recover_valleys:
            from .roof_valley_recovery import predict
        elif continuous_folds:
            from .valley_span_agreement import predict
        elif wing_ridges:
            from .roof_ridge_spans import predict
        elif detailed_crests:
            from .roof_crest_detail import predict
        elif direct_crests:
            from .direct_roof_crests import predict
        else:
            from .direct_valley_inference import predict

        outline = Polygon(obj["ring"], obj.get("holes") or [])
        gsd = network.grid(scene)[1]
        surface = None
        if missing_valleys or roof_geometry or supported_joins or crease_roles or simple_gables or gable_length or continuous_valleys or junction_completion or fold_refinement or roof_shapes or checked_shapes or wing_channels or confirmed_channels:
            from . import scene_measured_valleys
            surface = scene_measured_valleys.read_surface(directory, scene["image_sha256"])
        if aerial_branches or native_valleys or filter_valleys or connected_pitches or pitch_study:
            from .scene_valley_cache import predict as cached_aerial

            def aerial_drawing():
                return cached_aerial(root.parent / ".run/scene-valley-drawings", scene_id,
                                     object_id, raw, photo, outline, gsd, valley_engine,
                    evidence={"filter": valley_engine.DIGEST(valley_engine.__file__)} if filter_valleys or pitch_study else None)
            if connected_pitches or pitch_study:
                from .roof_shadow_eaves import for_scene
                locked = bool(obj.get("geometry_reviewed") or obj.get("roof_line_edits")
                              or obj.get("roof_geometry_source") == "reviewer-template")
                trace = for_scene(root.parent, scene, photo, outline, gsd, aerial_drawing, lock_eave=locked, include_wing_spans=wing_spans)
            else:
                trace = aerial_drawing()
        elif simple_gables or gable_length or continuous_valleys or junction_completion or fold_refinement or roof_shapes or checked_shapes or wing_channels or confirmed_channels:
            from .scene_valley_cache import predict_gable_valleys
            trace = predict_gable_valleys(root.parent / ".run/scene-valley-drawings", scene_id,
                                          object_id, raw, photo, outline, gsd, valley_engine, surface)
        elif (supported_joins or crease_roles) and surface is not None:
            trace = valley_engine.predict(photo, outline, gsd, surface=surface)
        elif roof_geometry:
            trace = predict(photo, outline, gsd, surface=surface)
        elif surface is not None:
            trace = scene_measured_valleys.predict(photo, outline, gsd, surface)
        elif valley_engine is None:
            trace = predict(photo, outline, gsd)
        else:
            from . import scene_valley_cache

            if bend_valleys or protected_bends:
                cached_predict = scene_valley_cache.predict_bend_valleys
            elif crest_repair:
                cached_predict = scene_valley_cache.predict_crest_repair
            elif joint_roof:
                cached_predict = scene_valley_cache.predict_joint
            else:
                cached_predict = scene_valley_cache.predict
            trace = cached_predict(root.parent / ".run/scene-valley-drawings", scene_id, object_id,
                                   raw, photo, outline, gsd, valley_engine)
        response = {"status": "direct_valleys" if direct_valleys else "direct_roof_crests",
                    "sourceSha256": scene["image_sha256"], "modelRetrace": trace}
        if continuous_folds or recover_valleys or distinct_folds or endpoint_folds or consensus_folds or guarded_folds or single_axes or stepped_ridges or weighted_valleys or gable_junctions or placed_valleys or aerial_valleys or seam_valleys or automatic_roof:
            from .ridge_crossings import crossing_candidates

            # Show unresolved interior intersections on the exact displayed layer.
            response["ridgeCrossingsForReview"] = {
                key: [{"lines": [a["id"], b["id"]], "point": xy.round(4).tolist()}
                      for a, b, xy in crossing_candidates(layer, gsd)]
                for key, layer in (("automatic", trace), ("review", trace["reviewCrests"]))
            }
        if recover_valleys:
            response["parallelValleysForReview"] = parallel_valley_checks(photo, outline, gsd, trace)
        return response
    result = _machine_drawing(root, scene, obj, photo, raw)
    if not include_review:
        return result
    assessed = assess(scene, obj, photo, result)
    try:
        if not (trace_valleys or experimental_valleys or assessed.get("contextDecisions") or assessed.get("status")=="image_reviewed"):
            from .roof_form_router import scene_layers

            routed=scene_layers(root.parent,scene,obj,photo,
                                lambda: scene_prediction(scene,obj,photo,specialist=specialist),compose)
            if routed is None:
                return assessed
            return {**assessed,"modelRetrace":routed[0],"modelDrawing":routed[1]}
        learned = scene_prediction(scene, obj, photo, specialist=specialist, review_selection=experimental_valleys)
        if learned is None:
            return assessed
        draw = trace_trial_drawing if trace_valleys else compose
        combined = draw(scene, obj, photo, learned)
        return {**assessed, "modelRetrace": learned, "modelDrawing": combined}
    except FoldModelUnavailable:
        return {**assessed, "modelStatus": "unavailable"}
    except (ValueError, ArithmeticError, GEOSException, cv2.error):
        return {**assessed, "modelStatus": "invalid_geometry"}


def _machine_drawing(root, scene, obj, photo, raw):
    scene_id, object_id, version = scene["id"], obj["id"], scene["model_signature"]
    # An addressed plan and street photo may belong to another building on the same aerial.
    packet_file = root / "roof-network-evidence" / scene_id / version / (object_id + ".json")
    context = {}
    if packet_file.is_file():
        try:
            evidence = json.loads(packet_file.read_bytes())
            result = network.inspect_roof(scene, obj, photo, evidence=evidence)
            return {**result, "contextStatus": "verified_end" if result.get("contextDecisions") else "no_applicable_end"}
        except (ValueError, KeyError, TypeError):
            context = {"contextStatus": "evidence_needs_review"}
    cache = root / "roof-network" / scene_id / (version + ".json")
    if cache.is_file():
        try:
            result = json.loads(cache.read_bytes())
        except json.JSONDecodeError:
            result = {}
        expected = cache_identity(scene, raw, recipe_hash())
        if result.get("identity") == expected and object_id in result.get("objects", {}):
            return {**result["objects"][object_id], **context}
    try:
        return {**network.inspect_roof(scene, obj, photo), **context}
    except (ValueError, RuntimeError, ArithmeticError, GEOSException, cv2.error) as error:
        return {"status": "needs_geometry_review", "reason": str(error)[:180], **context}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("object")
    parser.add_argument("version")
    parser.add_argument("--fieldwork-outline", action="store_true",
                        help="Fit to the saved Fieldwork eave when an outline review exists.")
    wings = parser.add_mutually_exclusive_group()
    wings.add_argument("--shadow-eaves", dest="wing_spans", action="store_const", const="shadow-eaves", help="Fit the main hipped roof separately from dark adjoining surfaces")
    wings.add_argument("--layered-pitches", dest="wing_spans", action="store_const", const="layered-pitches", help="Use layered evidence to fit a one-sided gable")
    wings.add_argument("--side-pitches", dest="wing_spans", action="store_const", const="side-pitches", help="Fit main pitches with side extensions")
    wings.add_argument("--joint-pitches", dest="wing_spans", action="store_const", const="joint-pitches", help="Fit all crests and valley arms at a common junction")
    wings.add_argument("--branch-planes", dest="wing_spans", action="store_const", const="branch-planes", help="Find interior valley junctions on pitched and mixed roofs")
    wings.add_argument("--shadow-planes", dest="wing_spans", action="store_const", const="shadow-planes", help="Fit shadowed eaves and connected planes together")
    wings.add_argument("--plane-intersections", dest="wing_spans", action="store_const", const="plane-intersections", help="Fit meeting planes and align the roof to the aerial")
    wings.add_argument("--valley-stops", dest="wing_spans", action="store_const", const="valley-stops", help="Fit valley ends against connected roof planes")
    wings.add_argument("--pitch-meetings", dest="wing_spans", action="store_const", const="pitch-meetings", help="Fit meeting pitches and align valley arms with the aerial")
    wings.add_argument("--valley-release", dest="wing_spans", action="store_const", const="valley-release", help="Rank valleys after fitting their ends to the active roof face")
    wings.add_argument("--valley-layouts", dest="wing_spans", action="store_const", const="valley-layouts", help="Fit valley junctions with adjacent hips and ridges")
    wings.add_argument("--valley-choices", dest="wing_spans", action="store_const", const="valley-choices", help="Compare nearby photographed valleys and complete supported roof corners")
    wings.add_argument("--valley-outlets", dest="wing_spans", action="store_const", const="valley-outlets", help="Find individual valleys and fit the projecting roof edge to the two outlets.")
    wings.add_argument("--valley-forks", dest="wing_spans", action="store_const", const="valley-forks", help="Fit two photographed valley arms to a common junction on the corrected outline.")
    wings.add_argument("--selected-valleys", dest="wing_spans", action="store_const", const="selected-valleys", help="Follow photographed valley banks and infer canopy-covered eaves.")
    wings.add_argument("--first-valleys", dest="wing_spans", action="store_const", const="first-valleys", help="Trace a first valley from a photographed eave on roofs without a valley.")
    wings.add_argument("--paired-valleys", dest="wing_spans", action="store_const", const="paired-valleys", help="Check photographed valley outlets and suggest the opposite branch of a roof wing.")
    wings.add_argument("--valley-planes", dest="wing_spans", action="store_const", const="valley-planes", help="Check the roof planes adjoining each unbound valley.")
    wings.add_argument("--colour-spans", dest="wing_spans", action="store_const", const="colour-spans", help="Recover supported valley sections and fit their two junctions.")
    wings.add_argument("--colour-junctions", dest="wing_spans", action="store_const", const="colour", help="Fit the two stops of a straight photographed valley.")
    wings.add_argument("--wing-junctions", dest="wing_spans", action="store_const", const="junctions", help="Rank competing valley endpoints against the aerial.")
    wings.add_argument("--wing-spans", action="store_true", help="Try the aerial small-pitch valley model on the connected drawing.")
    variation = parser.add_mutually_exclusive_group()
    variation.add_argument("--experimental-valleys", action="store_true")
    variation.add_argument("--trace-valleys", action="store_true")
    variation.add_argument("--direct-valleys", action="store_true")
    variation.add_argument("--direct-crests", action="store_true")
    variation.add_argument("--detailed-crests", action="store_true")
    variation.add_argument("--wing-ridges", action="store_true")
    variation.add_argument("--continuous-folds", action="store_true")
    variation.add_argument("--recover-valleys", action="store_true")
    variation.add_argument("--distinct-folds", action="store_true")
    variation.add_argument("--endpoint-folds", action="store_true")
    variation.add_argument("--consensus-folds", action="store_true")
    variation.add_argument("--guarded-folds", action="store_true")
    variation.add_argument("--single-axes", action="store_true")
    variation.add_argument("--stepped-ridges", action="store_true")
    variation.add_argument("--weighted-valleys", action="store_true")
    variation.add_argument("--gable-junctions", action="store_true")
    variation.add_argument("--placed-valleys", action="store_true")
    variation.add_argument("--aerial-valleys", action="store_true")
    variation.add_argument("--automatic-roof", action="store_true")
    variation.add_argument("--roof-faces", action="store_true")
    variation.add_argument("--face-release", action="store_true")
    variation.add_argument("--wing-axes", action="store_true")
    variation.add_argument("--wing-release", action="store_true")
    variation.add_argument("--guarded-wings", action="store_true")
    variation.add_argument("--full-valleys", action="store_true")
    variation.add_argument("--wide-missing-valleys", action="store_true")
    variation.add_argument("--roof-geometry", action="store_true")
    variation.add_argument("--supported-joins", action="store_true")
    variation.add_argument("--crease-roles", action="store_true")
    variation.add_argument("--valley-face-cuts", action="store_true")
    variation.add_argument("--joint-roof", action="store_true")
    variation.add_argument("--crest-repair", action="store_true")
    variation.add_argument("--bend-valleys", action="store_true")
    variation.add_argument("--junction-completion", action="store_true")
    variation.add_argument("--roof-shapes", action="store_true")
    variation.add_argument("--checked-shapes", action="store_true")
    variation.add_argument("--wing-channels", action="store_true")
    variation.add_argument("--confirmed-channels", action="store_true")
    variation.add_argument("--connected-pitches", action="store_true", help="Select photo-supported connected pitched faces using v50.1.")
    variation.add_argument("--pitch-study", action="store_true", help="Inspect the connected pitched hypothesis including low-confidence layouts.")
    variation.add_argument("--filter-valleys", action="store_true", help="Apply only the validated weak-valley filter to the v48.1 aerial drawing.")
    variation.add_argument("--native-valleys", action="store_true", help="Predict valleys from native roof-surface patches using v49.1.")
    variation.add_argument("--aerial-branches", action="store_true", help="Predict roof valleys from the original aerial and outline using v49.")
    variation.add_argument("--fold-refinement", action="store_true")
    variation.add_argument("--continuous-valleys", action="store_true")
    variation.add_argument("--gable-length", action="store_true")
    variation.add_argument("--simple-gables", action="store_true")
    variation.add_argument("--protected-bends", action="store_true")
    variation.add_argument("--valley-quality", action="store_true")
    variation.add_argument("--missing-valleys", action="store_true")
    variation.add_argument("--coverage-valleys", action="store_true")
    variation.add_argument("--edge-junction-valleys", action="store_true")
    variation.add_argument("--protected-valleys", action="store_true")
    variation.add_argument("--checked-endpoints", action="store_true")
    variation.add_argument("--learned-endpoints", action="store_true")
    variation.add_argument("--seam-valleys", action="store_true")
    args = parser.parse_args()
    if args.roof_geometry or args.supported_joins or args.crease_roles or args.valley_face_cuts or args.valley_quality or args.joint_roof or args.crest_repair or args.bend_valleys or args.protected_bends or args.simple_gables or args.gable_length or args.continuous_valleys or args.junction_completion or args.fold_refinement or args.roof_shapes or args.checked_shapes or args.wing_channels or args.confirmed_channels or args.aerial_branches or args.native_valleys or args.filter_valleys or args.connected_pitches or args.pitch_study:
        import onnxruntime as ort
        ort.disable_telemetry_events()
    print(json.dumps(query(Path("data"), args.scene, args.object, args.version, fieldwork_outline=args.fieldwork_outline, wing_spans=args.wing_spans, experimental_valleys=args.experimental_valleys, trace_valleys=args.trace_valleys, direct_valleys=args.direct_valleys, direct_crests=args.direct_crests, detailed_crests=args.detailed_crests, wing_ridges=args.wing_ridges, continuous_folds=args.continuous_folds, recover_valleys=args.recover_valleys, distinct_folds=args.distinct_folds, endpoint_folds=args.endpoint_folds, consensus_folds=args.consensus_folds, guarded_folds=args.guarded_folds, single_axes=args.single_axes, stepped_ridges=args.stepped_ridges, weighted_valleys=args.weighted_valleys, gable_junctions=args.gable_junctions, placed_valleys=args.placed_valleys, aerial_valleys=args.aerial_valleys, seam_valleys=args.seam_valleys, automatic_roof=args.automatic_roof, roof_faces=args.roof_faces, face_release=args.face_release, wing_axes=args.wing_axes, wing_release=args.wing_release, guarded_wings=args.guarded_wings, learned_endpoints=args.learned_endpoints, checked_endpoints=args.checked_endpoints, full_valleys=args.full_valleys, protected_valleys=args.protected_valleys, edge_junction_valleys=args.edge_junction_valleys, coverage_valleys=args.coverage_valleys, missing_valleys=args.missing_valleys, wide_missing_valleys=args.wide_missing_valleys, roof_geometry=args.roof_geometry, supported_joins=args.supported_joins, crease_roles=args.crease_roles, valley_face_cuts=args.valley_face_cuts, valley_quality=args.valley_quality, joint_roof=args.joint_roof, crest_repair=args.crest_repair, bend_valleys=args.bend_valleys, protected_bends=args.protected_bends, simple_gables=args.simple_gables, gable_length=args.gable_length, continuous_valleys=args.continuous_valleys, junction_completion=args.junction_completion, fold_refinement=args.fold_refinement, roof_shapes=args.roof_shapes, checked_shapes=args.checked_shapes, wing_channels=args.wing_channels, confirmed_channels=args.confirmed_channels, aerial_branches=args.aerial_branches, native_valleys=args.native_valleys, filter_valleys=args.filter_valleys, connected_pitches=args.connected_pitches, pitch_study=args.pitch_study), allow_nan=False), flush=True)
    # In this one-shot Mac worker the verified drawing and its cache are complete.
    # ONNX's native telemetry thread can abort while the C++ runtime is tearing down.
    if sys.platform == "darwin" and "onnxruntime" in sys.modules:
        os._exit(0)

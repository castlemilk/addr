"""Draw all supported roof creases on the registered aerial and selected eave."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import ImageChops
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box

from . import confirmed_roof_lines as confirmation
from . import pitch_junction_evidence as junctions
from . import roof_line_field as model
from . import scene_roof_network as scenes
from . import valley_endpoint_choice as endpoint_model
from .query_small_eaves import query as current_drawing
from .roof_skeleton_events import bounded_solver


def trace(
    photo,
    roof,
    g,
    optics,
    previous,
    *,
    confirmed=False,
    pitch_junctions=False,
    endpoint_choice=False,
    review=False,
    audit=None,
):
    """Return the captured strokes in the original scene frame, including on a finer crop."""
    native = optics.get("image", photo)
    views = optics.get("views", [])
    bx, by = optics.get("origin", (0, 0))
    k = optics.get("factor", 1)
    fitted = affine_transform(roof, [k, 0, 0, k, -bx * k, -by * k])
    if not box(0, 0, *native.size).covers(fitted.buffer(1.4 * k / g)):
        native, fitted, bx, by, k = photo, roof, 0, 0, 1
        views = []
    prior = [
        {**line, "points": ((np.asarray(line["points"]) - [bx, by]) * k).tolist()}
        for line in previous
    ]
    added = model.additions(native, fitted, g / k, prior)
    wide = len(added)
    if confirmed:
        # Different providers can serve the very same photograph.
        views = [
            v
            for v in views
            if v.size == native.size
            and ImageChops.difference(native.convert("RGB"), v.convert("RGB")).getbbox() is not None
        ]
        added = confirmation.check(native, views, fitted, g / k, prior, added)

    def project(line):
        return (np.asarray(line["points"]) / k + [bx, by]).tolist()

    version = confirmation.VERSION if confirmed else model.VERSION
    added = [
        {**line, "id": "field-" + str(i), "source": version} for i, line in enumerate(added, 1)
    ]
    if pitch_junctions or endpoint_choice:
        if confirmed:
            raise ValueError("Choose one roof-line comparison")
        candidates = [] if audit is not None or endpoint_choice else None
        lines, suggestions = junctions.predict(
            native,
            views,
            fitted,
            g / k,
            prior,
            added,
            audit=candidates,
            review=review or endpoint_choice,
        )
        version = junctions.VERSION
        if endpoint_choice:
            parent_candidates = candidates
            candidates = [] if audit is not None else None
            lines, suggestions = endpoint_model.predict(
                native,
                views,
                fitted,
                g / k,
                lines,
                suggestions,
                parent_candidates,
                review=review,
                audit=candidates,
            )
            version = endpoint_model.VERSION
        if audit is not None:
            audit.extend({**line, "points": project(line)} for line in candidates)
        result = []
        for i, line in enumerate(lines + suggestions, 1):
            row = {
                **line,
                "id": line.get("id", "junction-" + str(i)),
                "source": line.get("source", version),
                "points": project(line),
            }
            if "previousPoints" in row:
                row["previousPoints"] = project({"points": row["previousPoints"]})
            result.append(row)
        deferred = wide - sum(line.get("id", "").startswith("field-") for line in lines)
    else:
        result = [
            *previous,
            *[
                dict(
                    id=line["id"],
                    kind=line["kind"],
                    score=line["score"],
                    source=version,
                    points=project(line),
                )
                for line in added
            ],
        ]
        deferred = wide - len(added)
    return dict(
        version=version,
        deferred=deferred,
        lines=result,
        added=len(result) - len(previous),
        **(
            {
                "addedToWider": sum(not line.get("id") for line in lines),
                "reviewCount": len(suggestions),
            }
            if pitch_junctions or endpoint_choice
            else {}
        ),
        visibleSeams=[],
        roofFaces=[],
        apexes=[],
        status="automatic_line_field",
    )


def query(
    root,
    scene_id,
    object_id,
    version,
    *,
    confirmed=False,
    pitch_junctions=False,
    endpoint_choice=False,
    review=False,
):
    if (
        not scenes.ID.fullmatch(scene_id)
        or not scenes.ID.fullmatch(object_id)
        or not scenes.SHA.fullmatch(version)
    ):
        raise ValueError("Invalid roof selection")
    directory = root / "data/scenes" / scene_id
    raw = (directory / "latest.json").read_bytes()
    scene = json.loads(raw)
    if scene["id"] != scene_id or scene["model_signature"] != version:
        raise ValueError("The selected scene changed")
    next(o for o in scene["objects"] if o["id"] == object_id and o["kind"] == "building")
    photo = scenes.read_source(directory, scene)
    g = scenes.grid(scene)[1]
    optics = {}
    response = current_drawing(root, scene_id, object_id, version, drainage=True, optics=optics)
    # Retry a transient original-tile read once. The reported eave and the
    # line detector must use the same registered captures on either attempt.
    if response.get("automaticEave", {}).get("finerImage") == "unavailable" and not optics:
        response = current_drawing(root, scene_id, object_id, version, drainage=True, optics=optics)
    previous = response.get("modelRetrace")
    if previous is None:
        return response
    terrace_review = pitch_junctions and review
    low_slope = previous.get("roofForm", {}).get("family") == "low-slope"
    if low_slope and not terrace_review:
        return response
    auto = response["automaticEave"]
    basis = response.get("outlineBasis") or auto
    roof = Polygon(basis["ring"], basis.get("holes") or [])
    from .roof_cover_registration import resolve
    from .roof_form_router import draw
    from .roof_terrace_rims import for_review

    if low_slope:
        response["modelRetrace"] = for_review(photo, roof, g, previous, optics)
        return response

    def pitched():
        graph = trace(photo, roof, g, optics, previous["lines"], confirmed=confirmed,
                      pitch_junctions=pitch_junctions, endpoint_choice=endpoint_choice, review=review)
        return resolve(photo, roof, g, graph, scene.get("objects", []), optics, sparse=True)

    graph = draw(photo, roof, g, pitched, optics=optics, measured=previous)
    response["modelRetrace"] = for_review(photo, roof, g, graph, optics) if terrace_review else graph
    return response


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "object", "version"):
        cli.add_argument(name)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--confirmed", action="store_true")
    choice.add_argument("--pitch-junctions", action="store_true")
    choice.add_argument("--pitch-review", action="store_true")
    choice.add_argument("--endpoint-choice", action="store_true")
    choice.add_argument("--endpoint-review", action="store_true")
    args = cli.parse_args()
    with bounded_solver():
        result = query(
            Path("."),
            args.scene,
            args.object,
            args.version,
            confirmed=args.confirmed,
            pitch_junctions=args.pitch_junctions or args.pitch_review,
            endpoint_choice=args.endpoint_choice or args.endpoint_review,
            review=args.pitch_review or args.endpoint_review,
        )
    print(json.dumps(result, allow_nan=False), flush=True)
    # ORT can abort in its macOS telemetry callback during process teardown.
    if sys.platform == "darwin" and "onnxruntime" in sys.modules:
        os._exit(0)

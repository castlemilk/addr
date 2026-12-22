"""Freeze crest predictions separately from the eight existing blind Fieldwork review cards."""

import argparse
from pathlib import Path

from shapely.geometry import Polygon

from .. import fieldwork_review as fw
from .. import scene_roof_network as network
from ..scene_training import atomic_json
from .evaluate_roof_crests import OUT, frozen, model, read
from .prepare_direct_valleys import digest


def freeze(detail=False, wings=False, continuity=False):
    if continuity:
        from .. import roof_line_continuity
        from .train_line_continuity import REPORT

        card, _ = roof_line_continuity.registered(roof_line_continuity.REGISTRATION.read_bytes())
        predict, output = roof_line_continuity.predict, REPORT
    elif wings:
        from .. import roof_ridge_spans
        from .edit_wing_ridges import REPORT

        card, _ = roof_ridge_spans.registered(roof_ridge_spans.REGISTRATION.read_bytes())
        predict, output = roof_ridge_spans.predict, REPORT
    elif detail:
        from .. import roof_crest_detail
        from .edit_crest_weights import REPORT

        _, _, card = roof_crest_detail.deployed(roof_crest_detail.REGISTRATION.read_bytes())
        predict, output = roof_crest_detail.predict, REPORT
    else:
        _, card = frozen()
        predict, output = model.predict, OUT
    cohort = OUT.parent / "roof-network-rollout"
    original = cohort / "frozen-predictions.json"
    receipt = read(cohort / "fieldwork.json")
    if digest(original) != receipt["frozenPredictionsSha256"]:
        raise ValueError("The published blind cohort has changed")
    inputs = read(original)
    results = {}
    for entry in receipt["items"]:
        uid = entry["id"]
        row = inputs[uid]
        scene_id, oid = row["aerialId"].split("/")
        directory = Path("data/scenes") / scene_id
        scene = read(directory / "latest.json")
        photo = network.read_source(directory, scene)
        crop = row["crop"]
        if (
            scene["model_signature"] != row["signature"]
            or scene["image_sha256"] != crop["sourceImageSha256"]
        ):
            raise ValueError("Scene or original aerial changed")
        pixels = fw.crop_png(
            directory / (scene["image_sha256"] + ".png"),
            tuple(crop[k] for k in ("x0", "y0", "width", "height")),
        )
        if fw.sha256(pixels) != row["sourceSha256"] or entry["sourceSha256"] != row["sourceSha256"]:
            raise ValueError("Native crop does not reproduce the published photo")
        obj = next(o for o in scene["objects"] if o["id"] == oid and o["kind"] == "building")
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        prediction = predict(photo, roof, network.grid(scene)[1])
        results[uid] = dict(
            address=row["address"],
            physicalRoof=row["aerialId"],
            cropSha256=row["sourceSha256"],
            crop=crop,
            signature=row["signature"],
            lines=prediction["lines"],
            apexes=prediction["apexes"],
        )
        if detail or wings or continuity:
            results[uid]["reviewCrests"] = prediction["reviewCrests"]
    if results.keys() != inputs.keys():
        raise ValueError("Review cards differ from the published cohort")
    output.mkdir(parents=True, exist_ok=True)
    out = output / "fieldwork-blind.json"
    artifact = dict(
        checkpointSha256=card["checkpointSha256"],
        originalCohortSha256=digest(original),
        coordinates="Native pixels of the full source photo",
        project=receipt["project"],
        items=results,
    )
    if out.exists() and read(out) != artifact:
        raise ValueError(
            "Stored blind predictions differ. Use a separate comparison for changed inputs."
        )
    if not out.exists():
        atomic_json(out, artifact)
    print(len(results), "blind predictions verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--detail", action="store_true")
    version.add_argument("--wings", action="store_true")
    version.add_argument("--continuity", action="store_true")
    args = parser.parse_args()
    freeze(args.detail, args.wings, args.continuity)

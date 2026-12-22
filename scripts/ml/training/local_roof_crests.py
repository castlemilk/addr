"""Replay the registered weights against the six signed drawings and archived model-house crop."""

from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import direct_valley_inference, fold_retrace, scene_fold_model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from .evaluate_roof_crests import OUT, compare_valleys, frozen, marks, model, read, score, summarize
from .prepare_direct_valleys import digest


def additional_crests(prior, learned, g):
    """Keep the earlier drawing and list only distinct new crest geometry for a reviewer."""
    result = list(prior)
    for row in learned:
        if row["kind"] in ("ridge", "hip") and not any(
            direct_valley_inference.duplicate(
                np.asarray(old["points"]), np.asarray(row["points"]), g
            )
            for old in result
        ):
            result.append(row)
    return result


def local():
    engine, card = frozen()
    historic = {
        r["object"]: r for r in read(OUT.parent / "valley-direct/human-edits.json")["roofs"]
    }
    rows = []
    for rec, scene, obj, labelled, checked, photo in human_cases(Path("data")):
        saved = historic[obj["id"]]
        if (saved["referenceSha256"], saved["imageSha256"], saved["complete"]) != (
            rec["reviewSha256"],
            scene["image_sha256"],
            checked,
        ):
            raise ValueError("Signed review, photograph or completeness changed")
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = network.grid(scene)[1]
        frame = np.asarray(scene["pixel_to_meters"])
        native = np.linalg.inv(frame[:2])
        refs = {
            k: [((np.asarray(x) - frame[2]) @ native).tolist() for kind, x in labelled if kind == k]
            for k in ("ridge", "hip", "valley")
        }
        refs["apex"] = None
        historical = fold_retrace.scene_prediction(scene, obj, photo)
        previous = scene_fold_model.trace_trial_drawing(scene, obj, photo, historical)["lines"]
        raw = model.candidates(photo, roof, g, engine)
        lines, points = model.select(raw, card["thresholds"], g)
        combined = additional_crests(previous, lines, g)
        rows.append(
            dict(
                address=saved["address"],
                scene=scene["id"],
                object=obj["id"],
                complete=checked,
                sourceSha256=scene["image_sha256"],
                referenceSha256=rec["reviewSha256"],
                previous=score(refs, previous, [], g, checked),
                edited=score(refs, lines, points, g, checked),
                previousImage=score(refs, historical["lines"], [], g, checked),
                reviewOverlay=score(refs, combined, points, g, checked),
                candidatePool=score(refs, raw["ridge"] + raw["hip"], [], g, checked),
                valleys=compare_valleys(raw, photo, roof, g, card["thresholds"]["valley"]),
                apexPredictions=len(points),
            )
        )
    if len(rows) != len(historic):
        raise ValueError("Signed comparison set changed")
    summary = summarize(rows)
    summary["reviewOverlay"] = summarize([{**r, "edited": r["reviewOverlay"]} for r in rows])[
        "edited"
    ]
    summary["candidatePool"] = summarize([{**r, "edited": r["candidatePool"]} for r in rows])[
        "edited"
    ]
    atomic_json(
        OUT / "local.json",
        dict(
            checkpointSha256=card["checkpointSha256"],
            totals=summary,
            roofs=rows,
            apexReference="No independent summit point annotations",
        ),
    )
    return rows


def cambridge():
    engine, card = frozen()
    info = read(OUT.parent / "cambridge-hips/detector-input.json")
    prior = read(OUT.parent / "cambridge-network/prediction.json")
    historical = read(OUT.parent / "cambridge-network/historical-marks.json")
    path = OUT.parent / "cambridge-hips/original.png"
    if any(x["sourceSha256"] != digest(path) for x in (info, prior, historical)):
        raise ValueError("Archived model-house photo no longer matches the drawings")
    roof = Polygon(info["eave"]["ring"], info["eave"]["holes"])
    g = info["gsd"]
    with Image.open(path) as image:
        photo = image.convert("RGB")
    refs = {k: marks(historical["lines"], k) for k in ("ridge", "hip", "valley")}
    refs["apex"] = None
    previous = prior["reviewNetwork"]["lines"]
    raw = model.candidates(photo, roof, g, engine)
    current, points = model.select(raw, card["thresholds"], g)
    provenance = dict(
        imageSha256=info["sourceSha256"],
        fullImageSha256=info["sourceFullSha256"],
        originalCrop=info["sourceCrop"],
        reference=historical["provenance"],
        archivedModel="cambridge-network/prediction.json / reviewNetwork",
        previous=score(refs, previous, [], g, False),
        edited=score(refs, current, points, g, False),
        reviewOverlay=score(refs, additional_crests(previous, current, g), points, g, False),
        candidatePool=score(refs, raw["ridge"] + raw["hip"], [], g, False),
        apexPredictions=len(points),
        apexReference=None,
        drawing=dict(lines=current, apexes=points),
    )
    atomic_json(
        OUT / "cambridge.json", dict(checkpointSha256=card["checkpointSha256"], **provenance)
    )
    return photo, roof, previous, current, points, refs


if __name__ == "__main__":
    local()
    cambridge()

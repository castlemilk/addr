"""Replay checked human enclosure edits against both frozen methods on the same shops."""

import argparse
from pathlib import Path
from statistics import mean

from shapely.affinity import affine_transform
from shapely.errors import GEOSException
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from scripts.ml import fieldwork_review as fw
from scripts.ml.experiments.roof_benchmark.portion_feedback import portion_pixels
from scripts.ml.experiments.roof_benchmark.review_learning import (
    checked_receipt,
    human_event,
    locate,
    scene_model,
)
from scripts.ml.experiments.roof_benchmark.shop_batch import read
from scripts.ml.mooroolbark_support import overlap


def score_row(row, receipt, roof, export, model):
    """Return a hold reason or paired results. Model coordinates and distances are in metres."""
    base, doc = receipt["document"], row["document"]
    meta = base["metadata"]["addr"]
    (mark,) = base["annotations"]
    if not (
        receipt["family"] == fw.OCCUPANCY_FAMILY
        and meta["trainingEligible"] is False
        and receipt["itemId"] == base["id"] == row["itemId"] == doc["id"]
        and receipt["revision"] == row["receiptRevision"]
        and receipt["origin"] == export["origin"]
        and receipt["projectId"] == export["projectId"]
        and fw._same(row["originalEstimate"], mark)
        and fw._same(base["metadata"], doc["metadata"])
        and fw._same(base["source"], doc["source"])
        and meta["roofPortionItemId"] == roof["id"]
        and base["source"]["imageSha256"] == roof["source"]["imageSha256"]
        and fw._same(meta["crop"], roof["metadata"]["addr"]["crop"])
        and fw._same(meta["base"], roof["metadata"]["addr"]["base"])
    ):
        raise ValueError(
            "The estimate, original roof or human edit has a different source or scope"
        )
    event = row["fieldwork"]
    if not (
        row["lastEventMatches"]
        and human_event(row, export["cursor"], export["origin"], include_signed_in_users=True)
        and row["receiptRevision"] < event["humanRevision"] <= event["revision"] == doc["revision"]
    ):
        return {"status": "awaiting human geometry"}
    if doc["status"] == "rejected":
        return {"status": "reviewer rejected the estimate"}
    crop = meta["crop"]
    parts = []
    for item in doc["annotations"]:
        addr = item.get("properties", {}).get("addr", {})
        edit = addr.get("overrides") or {}
        if edit.get("source") == "fieldwork-user-feedback" and edit.get("status") == "rejected":
            continue
        if not (
            addr.get("objectId") == item["id"]
            and edit.get("source") == "fieldwork-user-feedback"
            and edit.get("status") == "confirmed"
            and edit.get("geometry_reviewed") is True
            and not edit.get("review_issues")
            and edit.get("visibility") in (None, "", "full")
            and (item.get("geometry") or {}).get("type") == "Polygon"
        ):
            return {"status": "awaiting checked geometry for every component"}
        try:
            edited = shape(item["geometry"])
        except (GEOSException, KeyError, ValueError, TypeError, IndexError):
            return {"status": "human outline needs a source-frame check"}
        if (
            not edited.is_valid
            or edited.is_empty
            or edited.area <= 0
            or min(edited.bounds) < -1e-9
            or max(edited.bounds) > 1.000000001
        ):
            return {"status": "human outline outside the review image or invalid"}
        pixels = affine_transform(edited, [crop["width"], 0, 0, crop["height"], 0, 0])
        if edit.get("ring"):
            try:
                saved = Polygon(edit["ring"], edit.get("holes") or [])
            except (GEOSException, ValueError, TypeError, IndexError):
                return {"status": "saved drawing needs a source-frame check"}
            if not saved.is_valid or not pixels.equals_exact(saved, 1e-5):
                return {"status": "saved drawing and displayed geometry disagree"}
        elif item["id"] != mark["id"] or not fw._same(item["geometry"], mark["geometry"]):
            return {"status": "changed outline needs its saved native drawing"}
        parts.append(affine_transform(pixels, [1, 0, 0, 1, crop["x0"], crop["y0"]]))
    if not parts:
        return {"status": "awaiting a completed enclosure"}
    (a, b), (c, d), (e, f) = model["pixel_to_meters"]
    transform = [a, c, b, d, e, f]
    truth = affine_transform(unary_union(parts), transform)
    scores = {}
    for name, candidate in [("roof", roof), ("room", base)]:
        geom = affine_transform(portion_pixels(candidate), transform)
        scores[name] = {
            "iou": overlap(geom, truth),
            "maxEdgeDifferenceM": geom.boundary.hausdorff_distance(truth.boundary),
        }
    return {
        "status": "human-checked",
        "humanRevision": event["humanRevision"],
        "humanChange": event["cursor"],
        "humanAreaM2": truth.area,
        "scores": scores,
    }


def replay(folder, export, receipts=None, scenes=Path("data/scenes")):
    before, links = read(folder / "before.json"), read(folder / "review-links.json")
    if (before["origin"], before["project"]) != (export["origin"], export["projectId"]):
        raise ValueError("Different Fieldwork export for this batch")
    receipts = receipts or fw._default_dir(before["project"]) / "review" / "items"
    rows = {r["itemId"]: r for r in export["estimates"]}
    results = {}

    def evaluate(unit, item_id, expected=None):
        receipt = checked_receipt(receipts, item_id, before["origin"])
        doc = receipt["document"]
        if expected and not all(
            fw._same(expected[k], doc[k]) for k in ("annotations", "metadata", "source")
        ):
            raise ValueError(
                "The frozen enclosure differs from the original estimate used in the recheck"
            )
        locate(doc, scenes, verify_pixels=True)
        meta = doc["metadata"]["addr"]
        model = scene_model(scenes, meta["sceneId"], meta["base"]["modelSignature"])
        return score_row(rows[item_id], receipt, before["shops"][unit], export, model)

    for unit, link in links.items():
        results[unit] = evaluate(unit, link["itemId"])
    checked = [r["scores"] for r in results.values() if r["status"] == "human-checked"]
    methods = {
        method: {
            metric: mean(s[method][metric] for s in checked) if checked else None
            for metric in ("iou", "maxEdgeDifferenceM")
        }
        for method in ("roof", "room")
    }
    report = {
        "cursor": export["cursor"],
        "checkedShops": len(checked),
        "totalShops": len(results),
        "byUnit": results,
        "pairedMethods": methods,
        "scope": "Agreement with assisted human enclosure reviews",
        "trainingEligible": False,
    }
    # A retained enclosure has the same before and after polygon in this batch.
    packet = folder / "footprints.geojson"
    rechecks = (
        [
            f["properties"]
            for f in read(packet)["features"]
            if f["properties"].get("role") == "existing-enclosure"
        ]
        if packet.exists()
        else []
    )
    if rechecks:
        paired = {}

        def comparison(result, before_key):
            scores = result.get("scores", {})
            return {
                "status": result["status"],
                "before": scores.get(before_key),
                "after": scores.get("room"),
            }

        for unit, result in results.items():
            paired[unit] = comparison(result, "roof")
        for ref in rechecks:
            unit = ref["unit"]
            old = before["occupancyDocuments"][unit]
            if unit in paired or old["id"] != ref["estimateItemId"]:
                raise ValueError("Ambiguous membership in the enclosure review")
            result = evaluate(unit, old["id"], expected=old)
            paired[unit] = comparison(result, "room")
        report["batchComparison"] = {
            "total": len(paired),
            "humanChecked": sum(r["status"] == "human-checked" for r in paired.values()),
            "byUnit": paired,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument(
        "--export", required=True, type=Path, help="Occupancy estimate file from a Fieldwork pull"
    )
    args = parser.parse_args()
    result = replay(args.run, read(args.export))
    fw.write_json(args.run / ("human-boundaries-" + str(result["cursor"]) + ".json"), result)
    batch = result.get("batchComparison")
    checked, total = (
        (batch["humanChecked"], batch["total"])
        if batch
        else (result["checkedShops"], result["totalShops"])
    )
    print(f"{checked}/{total} footprints have a verified human enclosure check.")

"""Rescore frozen shared-roof traces against subsequent human edits in a Fieldwork export."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from shapely.geometry import Polygon, box

from ... import fieldwork_review as fw
from ...harnessing.judge import outline_metrics
from .portion_feedback import portion_pixels
from .review_learning import checked_receipt, human_event


def compare(batch, decisions, inventory, receipts):
    origin = batch["origin"]
    cursor = decisions["cursor"]
    if any(snapshot["origin"] != origin or snapshot["projectId"] != batch["project"]
           or str(snapshot["cursor"]) != str(cursor) for snapshot in (decisions, inventory)):
        raise ValueError("Fieldwork export identity or cursor mismatch")
    records = {row["itemId"]: row for row in inventory["physicalRoofItems"]}
    rows = []
    for case in batch["wholeRoofs"]:
        item = case["item"]
        publication = checked_receipt(receipts, item, origin)
        document = publication["document"]
        meta = document["metadata"]["addr"]
        row = records[item]
        if not (fw._commercial_receipt(publication, document, origin, fw.COMMERCIAL_PHYSICAL_FAMILY)
                and row["receiptRevision"] == publication["revision"]
                and row["proposalId"] == case["proposalId"] == meta["proposalId"]
                and case["sourceImage"] == meta["base"]["imageSha256"]
                and case["sourceModel"] == meta["base"]["modelSignature"]):
            raise ValueError("Frozen roof or source mismatch for " + item)
        frame = meta["crop"]
        extent = box(0, 0, frame["sourceWidth"], frame["sourceHeight"])
        shapes = {name: Polygon(outline["ring"], outline.get("holes", []))
                  for name, outline in case["sourcePixelTraces"].items()}
        if any(not g.is_valid or (not g.is_empty and not extent.covers(g)) for g in shapes.values()):
            raise ValueError("Invalid frozen geometry for " + item)
        if shapes["published"].symmetric_difference(portion_pixels(document)).area > 1e-6:
            raise ValueError("Published trace differs from the original Fieldwork receipt for " + item)
        pitch = case["metresPerPixel"]
        if not (math.isfinite(pitch) and pitch > 0):
            raise ValueError("Invalid ground sampling distance for " + item)
        feedback = [d for d in decisions["decisions"] if d["itemId"] == item]
        result = {"item": item, "address": case["address"], "status": "awaiting human edit"}
        rows.append(result)
        if not feedback:
            continue
        if len(feedback) != 1:
            raise ValueError("Multiple current decisions for " + item)
        d = feedback[0]
        event = d["fieldwork"]
        if not (human_event(d, cursor, origin) and d.get("family") == fw.COMMERCIAL_PHYSICAL_FAMILY
                and publication["revision"] < event["humanRevision"] <= event["revision"] == row["revision"]
                and all(d.get(k) == meta[k] for k in ("sceneId", "scope", "roofGroup", "proposalId", "unitPfis"))
                and d.get("allTargetGeometryChecked") is True
                and set(d.get("checkedTargetIds", [])) == set(meta["targetIds"])
                and not any(d.get(k) for k in ("conflict", "contextFeedback", "unread"))
                and d.get("itemStatus") != "rejected"):
            result["status"] = "awaiting a complete verified human geometry check"
            continue
        changes = d["targetFeedback"]
        if not any(changes[k].get("geometry") for k in meta["targetIds"]):
            result["status"] = "human confirmed the existing outline"
            continue
        reference = portion_pixels(document, changes)
        scores = {}
        for name, g in shapes.items():
            if g.is_empty:
                scores[name] = {"iou": 0.0, "boundary_f": 0.0}
            else:
                metrics = outline_metrics(reference, g, pitch)
                scores[name] = {k: metrics[k] for k in ("iou", "boundary_f")}
        result.update(status="human edited the outline", humanRevision=event["humanRevision"], scores=scores)
    scored = [r["scores"] for r in rows if "scores" in r]
    averages = {name: {metric: mean(s[name][metric] for s in scored) for metric in ("iou", "boundary_f")}
                for name in scored[0]} if scored else None
    return {"cursor": cursor, "wholeRoofs": len(rows), "humanEdited": len(scored),
            "meanOnEditedRoofs": averages, "sites": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Comparison JSON containing the frozen source-pixel traces")
    parser.add_argument("decisions", type=Path, help="decisions-<cursor>.json from a standard Fieldwork pull")
    args = parser.parse_args()
    batch = json.loads(args.batch.read_bytes())
    decisions = json.loads(args.decisions.read_bytes())
    inventory = args.decisions.with_name(f"commercial-items-{decisions['cursor']}.json")
    receipts = fw._default_dir(batch["project"]) / "review/items"
    print(json.dumps(compare(batch, decisions, json.loads(inventory.read_bytes()), receipts), indent=2))


if __name__ == "__main__":
    main()

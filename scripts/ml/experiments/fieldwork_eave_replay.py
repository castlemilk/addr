"""Freeze image-only eave refinements, then score them against source-bound Fieldwork edits."""

import argparse
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon, mapping, shape

from .. import fieldwork_review as fw
from ..mooroolbark_pilot_audit import boundary_agreement
from ..mooroolbark_register import BASE
from ..mooroolbark_roof_matcher import read
from ..mooroolbark_support import overlap
from ..scene_training import atomic_json
from .address_model import photo_eaves
from .roof_benchmark import review_learning as reviews

FAMILIES = {"corner", "cut", "lot", "trace", "join", "split", "unit"}


def ring(obj):
    return Polygon(obj["ring"], obj.get("holes", []))


def source_snapshot(path):
    doc = read(path)
    if (
        doc["origin"] != fw.DEFAULT_REMOTE_URL
        or doc["projectId"] != fw.DEFAULT_PROJECT
        or doc["source"] != "human:fieldwork"
    ):
        raise ValueError("Wrong Fieldwork decision snapshot")
    return doc


def freeze(decisions, output, root=Path(".")):
    """Load original model geometry and RGB. Human polygons are accessed only by the later scoring step."""
    snap = source_snapshot(decisions)
    receipts = root / reviews.SYNC / fw.DEFAULT_PROJECT / "review/items"
    scenes = root / "data/scenes"
    records = {}
    excluded = Counter()
    with closing(
        sqlite3.connect((root / BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for a in snap["decisions"]:
            if (
                not a.get("edited")
                or a.get("kind") != "building"
                or a["family"] not in FAMILIES
                or not reviews.human_event(
                    a, snap["cursor"], snap["origin"], include_signed_in_users=True
                )
            ):
                continue
            if len(a.get("objectIds") or []) != 1:
                excluded["multiple_source_objects"] += 1
                continue
            doc = reviews.checked_receipt(receipts, a["itemId"], snap["origin"])["document"]
            meta = doc["metadata"]["addr"]
            sid = meta["sceneId"]
            base = meta["base"]
            oid = a["objectIds"][0]
            if (
                meta["objectIds"] != a["objectIds"]
                or a["sceneId"] != sid
                or meta["proposalId"] != a["proposalId"]
                or meta["proposedRingSha"] != a["proposedRingSha"]
            ):
                raise ValueError("Proposal, object or image mismatch for " + a["itemId"])
            reviews.locate(doc, scenes, verify_pixels=True)
            model = reviews.scene_model(scenes, sid, base["modelSignature"])
            grouped = base["imageSha256"] + "/" + oid
            objects = [o for o in model["objects"] if o["id"] == oid and o["kind"] == "building"]
            if len(objects) != 1:
                excluded["archived_building_not_unique"] += 1
                continue
            obj = objects[0]
            before = ring(obj)
            if before.area <= 0 or not before.is_valid:
                excluded["invalid_machine_outline"] += 1
                continue
            if grouped in records:
                prior = records[grouped]
                if not shape(prior["before"]).equals_exact(before, 1e-6):
                    prior["earlierConflict"] = True
                prior["items"].append(a["itemId"])
                continue
            with Image.open(scenes / sid / (base["imageSha256"] + ".png")) as image:
                result, evidence = photo_eaves(obj, image.convert("RGB"), model)
            after = ring(result)
            if after.is_empty or not after.is_valid:
                raise ValueError("Invalid fitted geometry for " + oid)
            addresses = db.execute(
                "SELECT pfi,title,zone_context,address_result FROM coverage WHERE active AND numbered AND aerial_id=? AND scene=?",
                (sid + "/" + oid, sid),
            ).fetchall()
            records[grouped] = {
                "photo": base["imageSha256"],
                "scene": sid,
                "objectId": oid,
                "axes": model["pixel_to_meters"][:2],
                "source_signature": base["modelSignature"],
                "before": mapping(before),
                "after": mapping(after),
                "items": [a["itemId"]],
                "current_address": addresses[0] if len(addresses) == 1 else None,
                "fit": evidence,
            }
    frozen = {
        "snapshot_sha256": fw.sha_file(decisions),
        "model": "bounded-original-photo-eaves",
        "records": records,
        "excluded": dict(excluded),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if not fw._same(read(output), frozen):
            raise ValueError("Refusing to replace a different frozen evaluation")
    else:
        atomic_json(output, frozen)
    return frozen


def summarize(rows):
    return {
        "n": len(rows),
        "changed": sum(r["changed"] for r in rows),
        "status": dict(Counter(r["status"] for r in rows)),
        **{
            side: {
                key: float(np.mean([r[side][key] for r in rows])) if rows else None
                for key in ("iou", "mean_eave_m", "f1_within_05m")
            }
            for side in ("before", "after")
        },
    }


def judge(decisions, predictions, output):
    snap = source_snapshot(decisions)
    frozen = read(predictions)
    if frozen["snapshot_sha256"] != fw.sha_file(decisions):
        raise ValueError("Human reference export differs from the frozen run")
    lookup = {a["itemId"]: a for a in snap["decisions"]}
    excluded = Counter(frozen["excluded"])
    rows = []
    for key, r in frozen["records"].items():
        refs = []
        for item in r["items"]:
            d = lookup[item]
            rings = d.get("editedRingFrame")
            if rings:
                g = Polygon(rings[0], rings[1:])
                if g.is_valid and g.area > 0:
                    refs.append((g, d))
        if not refs:
            excluded["missing_valid_human_edit"] += 1
            continue
        target, a = refs[0]
        if r.get("earlierConflict") or any(
            target.symmetric_difference(g).area > 1e-4 for g, _ in refs[1:]
        ):
            excluded["conflicting_reference_or_source_geometry"] += 1
            continue
        row = {
            "object": key,
            "items": [d["itemId"] for _, d in refs],
            "status": a["status"],
            "human_geometry_reviewed": a.get("geometryReviewed"),
            "address": r["current_address"],
            "changed": not shape(r["before"]).equals_exact(shape(r["after"]), 0.0001),
        }
        for side in ("before", "after"):
            geometry = shape(r[side])
            metric = boundary_agreement(geometry, target, r["axes"])
            row[side] = {
                "iou": overlap(target, geometry),
                "mean_eave_m": metric["mean_error_m"],
                "f1_within_05m": metric["f1_within_0_5m"],
            }
        rows.append(row)
    report = {
        "predictions_sha256": fw.sha_file(predictions),
        "snapshot_sha256": frozen["snapshot_sha256"],
        "all": summarize(rows),
        "address_bound_residential": summarize(
            [r for r in rows if r["address"] and r["address"][2] == "residential"]
        ),
        "excluded": dict(excluded),
        "per_roof": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("freeze", "score"):
        command = sub.add_parser(action)
        command.add_argument("--decisions", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if action == "score":
            command.add_argument("--predictions", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "freeze":
        print(len(freeze(args.decisions, args.out)["records"]), "frozen roof objects")
    else:
        print(judge(args.decisions, args.predictions, args.out)["all"])

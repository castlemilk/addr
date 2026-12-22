"""Replay human outline decisions and prepare the next Mooroolbark commercial review round."""

import argparse
import csv
import hashlib
import io
import json
import math
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.affinity import scale, translate
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ... import fieldwork_review as fw
from ...mooroolbark_register import BASE
from ...scene_focus import frame_polygon
from ...scene_training import atomic_json, atomic_text
from ...structure_kinds_model import SoftmaxHead
from ...training.common import frame_tile_groups
from .commercial_acquisition import acquire
from .fieldwork_batch import REVIEW, SYNC, TRAIN, link, read, review_geography
from .portion_feedback import assessed_feature

HOLDOUT = Path(__file__).with_name("mooroolbark-portion-holdout.json")
FEATURES = (
    "one_minus_iou",
    "absolute_log_area_ratio",
    "relative_edge_distance",
    "concavity",
    "rectangularity_loss",
)
FAMILIES = {"corner", "cut", "lot", "shadow", "split", "unit"}
PROTOCOL = {
    "target": "Would a human request a change to this particular proposal?",
    "features": list(FEATURES),
    "labels": {"right": "accept", "partly": "rework", "edited": "rework", "wrong": "rework"},
    "baseline": "Descending 1 minus overlap between the original and proposed outlines",
    "candidate": "Standardised two-class logistic regression with L2=2, refitted per fold",
    "validation": "Five deterministic folds of connected training-pool groups. No shared scene, image, object, touched tile or intersecting review crop across folds.",
    "budget": "Top quarter of out-of-fold scores, rounded up. Ties break by item ID.",
    "scope": "Geometry-only sampling experiment. The fitted score never changes a Fieldwork decision or enters roof detection.",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def outline(document, label):
    """Use only published current/proposed polygons, including holes and detached parts."""
    source = document["source"]
    parts = []
    for mark in document["annotations"]:
        if mark.get("labelId") != f"{REVIEW}-{label}":
            continue
        geom = shape(mark["geometry"])
        if (
            geom.geom_type not in {"Polygon", "MultiPolygon"}
            or geom.is_empty
            or not geom.is_valid
            or geom.area <= 0
        ):
            raise ValueError("invalid polygon")
        if min(geom.bounds) < -1e-7 or max(geom.bounds) > 1.0000001:
            raise ValueError("polygon extends beyond evidence")
        parts.append(scale(geom, xfact=source["width"], yfact=source["height"], origin=(0, 0)))
    if not parts:
        raise ValueError("missing current or proposed outline")
    return unary_union(parts)


def features(document):
    current, proposal = outline(document, "current"), outline(document, "proposed")
    # GEOS tests vertical candidate axes by division before selecting the rectangle.
    with np.errstate(divide="ignore", invalid="ignore"):
        rectangle_area = proposal.minimum_rotated_rectangle.area
    if not math.isfinite(rectangle_area) or rectangle_area <= 0:
        raise ValueError("invalid enclosing rectangle")
    return [
        1 - current.intersection(proposal).area / current.union(proposal).area,
        abs(math.log(proposal.area / current.area)),
        current.boundary.hausdorff_distance(proposal.boundary) / math.sqrt(current.area),
        1 - proposal.area / proposal.convex_hull.area,
        1 - proposal.area / rectangle_area,
    ]


def checked_receipt(folder, item_id, origin):
    if Path(item_id).name != item_id:
        raise ValueError("invalid Fieldwork item ID")
    receipt = read(folder / (item_id + ".json"))
    doc = receipt["document"]
    if not (
        receipt["origin"] == origin
        and receipt["projectId"] == doc["projectId"] == REVIEW
        and receipt["itemId"] == doc["id"] == item_id
        and receipt["revision"] == doc["revision"]
        and doc["adapter"] == "addr-scene"
        and receipt["family"] == doc["metadata"]["addr"]["family"]
    ):
        raise ValueError("publication receipt identity mismatch for " + item_id)
    return receipt


@lru_cache(maxsize=32)
def scene_model(directory, scene, signature):
    return read(directory / scene / "models" / (signature + ".json"))


@lru_cache(maxsize=512)
def image_hash(path):
    return fw.sha_file(path)


def original_crop(document, scenes):
    meta = document["metadata"]["addr"]
    crop, sha = meta["crop"], meta["base"]["imageSha256"]
    bounds = tuple(crop[k] for k in ("x0", "y0", "width", "height"))
    image = scenes / meta["sceneId"] / (sha + ".png")
    full = bounds == (0, 0, crop["sourceWidth"], crop["sourceHeight"])
    pixels = image.read_bytes() if full else fw.crop_png(image, bounds)
    if (
        image_hash(image) != sha
        or hashlib.sha256(pixels).hexdigest() != document["source"]["imageSha256"]
    ):
        raise ValueError("source image or crop hash mismatch for " + document["id"])
    return pixels


def locate(document, scenes, verify_pixels=False):
    """Resolve the precise geography of the image shown to the reviewer."""
    meta, source = document["metadata"]["addr"], document["source"]
    base, crop = meta["base"], meta["crop"]
    sid, signature = meta["sceneId"], base["modelSignature"]
    model = scene_model(scenes, sid, signature)
    sha, w, h = base["imageSha256"], model["image_width"], model["image_height"]
    x, y, cw, ch = (crop[k] for k in ("x0", "y0", "width", "height"))
    if not (
        sha == crop["sourceImageSha256"] == model["image_sha256"]
        and model["model_signature"] == signature
        and (w, h) == (crop["sourceWidth"], crop["sourceHeight"])
        and (cw, ch) == (source["width"], source["height"])
        and source["sceneId"] == sid
        and source["imageSha256"] == source["image"]["sha256"]
        and all(type(n) is int for n in (x, y, cw, ch))
        and 0 <= x < x + cw <= w
        and 0 <= y < y + ch <= h
    ):
        raise ValueError("source frame mismatch for " + document["id"])
    if verify_pixels:
        original_crop(document, scenes)
    p2m, m2p = fw.crop_frame(model["pixel_to_meters"], model["meters_to_pixel"], x, y)
    cropped = {
        **model,
        "image_width": cw,
        "image_height": ch,
        "pixel_to_meters": p2m,
        "meters_to_pixel": m2p,
    }
    footprint = frame_polygon(cropped)
    if footprint is None:
        raise ValueError("missing crop geography for " + document["id"])
    return footprint, set(frame_tile_groups(cropped))


def clean_manifest(directory):
    hashes = {}
    for version, splits in (
        ("dataset-v2-trainclean", ["train"]),
        ("dataset-v1", ["train", "val", "test"]),
        ("dataset-v2", ["train", "val", "test"]),
    ):
        manifest = read(directory / version / "manifest.json")
        if version.endswith("trainclean") and manifest.get("disjointness_ok") is not True:
            raise ValueError("clean training manifest failed its split checks")
        for split in splits:
            name = split + ".json"
            path = directory / version / name
            hashes[str(path.relative_to(directory))] = fw.sha_file(path)
            if hashes[str(path.relative_to(directory))] != manifest["files"][name]:
                raise ValueError(f"{version}/{name} does not match the dataset manifest")
    return read(directory / "dataset-v2-trainclean/train.json"), hashes


def human_event(row, cursor, origin, *, include_signed_in_users=False):
    def credited(actor):
        # Authenticated browser sessions have a server-stamped user:<UID> actor.
        return actor in fw.SHARED_ACTORS or (include_signed_in_users and isinstance(actor, str)
                                            and actor.startswith('user:') and 0 < len(actor[5:].encode()) <= 128)

    event = row.get("fieldwork", {})
    return (
        event.get("source") == "human:fieldwork"
        and credited(event.get("actor"))
        and bool(event.get("changeActors"))
        and all(credited(actor) for actor in event["changeActors"])
        and event.get("projectId") == REVIEW
        and event.get("origin") == origin
        and str(event.get("pullCursor")) == str(cursor)
        and event.get("itemId") == row["itemId"]
        and isinstance(event.get("humanRevision"), int)
        and event["humanRevision"] <= event["revision"]
    )


def decision_rows(
    snapshot,
    receipts,
    images,
    frames,
    protected,
    reserved_tiles,
    reserved_ids,
    reserved_images,
    scenes,
):
    rows, counts = [], Counter()
    for row in snapshot["decisions"]:
        sid, item_id = row.get("sceneId"), row["itemId"]
        if (
            sid not in images
            or row.get("kind") != "building"
            or row["family"] not in FAMILIES
            or row.get("word") not in PROTOCOL["labels"]
            or any(row.get(k) for k in ("conflict", "exceptions", "flags", "unread"))
        ):
            continue
        counts["candidate_decisions"] += 1
        if not human_event(row, snapshot["cursor"], snapshot["origin"]):
            counts["unattributed"] += 1
            continue
        if (
            item_id in reserved_ids
            or sid in reserved_images
            or images[sid]["sha256"] in reserved_images
        ):
            counts["reserved_item_or_image"] += 1
            continue
        receipt = checked_receipt(receipts, item_id, snapshot["origin"])
        doc = receipt["document"]
        meta, image = doc["metadata"]["addr"], images[sid]
        crop, event = meta["crop"], row["fieldwork"]
        if not (
            event["humanRevision"] > receipt["revision"]
            and receipt["family"] == row["family"]
            and meta["sceneId"] == sid
            and meta.get("objectIds") == row.get("objectIds")
            and meta.get("objectIds")
            and meta.get("proposalId") == row.get("proposalId")
            and meta.get("proposedRingSha") == row.get("proposedRingSha")
            and crop["sourceImageSha256"] == image["sha256"]
            and (crop["sourceWidth"], crop["sourceHeight"]) == (image["width"], image["height"])
        ):
            counts["unbound"] += 1
            continue
        footprint, tiles = locate(doc, scenes, verify_pixels=True)
        if reserved_tiles & tiles or len(protected.query(footprint, predicate="intersects")):
            counts["reserved_geography"] += 1
            continue
        try:
            values = features(doc)
        except ValueError:
            counts["incomplete_geometry"] += 1
            continue
        whole = scene_model(scenes, sid, meta["base"]["modelSignature"])
        whole_frame = frame_polygon(whole)
        if not frames[sid].equals_exact(whole_frame, 1e-10):
            counts["changed_geographic_frame"] += 1
            continue
        rows.append(
            {
                "item": item_id,
                "scene": sid,
                "family": receipt["family"],
                "image": image["sha256"],
                "crop": doc["source"]["imageSha256"],
                "objects": sorted(meta["objectIds"]),
                "proposal": meta["proposalId"],
                "ring": meta["proposedRingSha"],
                "human_revision": event["humanRevision"],
                "word": row["word"],
                "label": PROTOCOL["labels"][row["word"]],
                "features": values,
                "tiles": sorted(tiles),
                "_footprint": footprint,
                "receipt_sha256": fw.sha_file(receipts / (item_id + ".json")),
                "whole_frame_clear": not reserved_tiles.intersection(frame_tile_groups(whole))
                and not len(protected.query(whole_frame, predicate="intersects")),
            }
        )
    distinct = defaultdict(list)
    for row in rows:
        distinct[(row["image"], tuple(row["objects"]), row["ring"], tuple(row["features"]))].append(
            row
        )
    accepted = []
    for group in distinct.values():
        if len({r["label"] for r in group}) != 1:
            counts["conflicting_duplicates"] += len(group)
            continue
        counts["duplicate_decisions"] += len(group) - 1
        accepted.append(min(group, key=lambda r: r["item"]))
    return sorted(accepted, key=lambda r: r["item"]), dict(counts)


def group_rows(rows):
    """Transitive links keep alternate captures, nearby ground and repeated edits together."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    trees = STRtree([r["_footprint"] for r in rows])
    seen = {}
    for i, row in enumerate(rows):
        keys = [("scene", row["scene"]), ("image", row["image"])]
        keys.extend(("tile", t) for t in row["tiles"])
        keys.extend(("object", oid) for oid in row["objects"])
        for other in [
            *(seen.setdefault(k, i) for k in keys),
            *trees.query(row["_footprint"], predicate="intersects"),
        ]:
            parent[root(i)] = root(int(other))
    members = defaultdict(list)
    for i, row in enumerate(rows):
        members[root(i)].append(row["item"])
    for i, row in enumerate(rows):
        row["group"] = digest(sorted(members[root(i)]))[:16]


def top_quarter(rows, scores):
    k = math.ceil(len(rows) / 4)
    indices = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i]["item"]))[:k]
    hits = sum(rows[i]["label"] == "rework" for i in indices)
    positives = sum(r["label"] == "rework" for r in rows)
    return {
        "reviewed": k,
        "changes_found": hits,
        "all_changes": positives,
        "precision": hits / k if k else None,
        "recall": hits / positives if positives else None,
        "items": [rows[i]["item"] for i in indices],
    }


def replay(rows):
    groups = sorted({r["group"] for r in rows}, key=lambda g: digest(["review-fold-v1", g]))
    classes = ["accept", "rework"]
    labels = Counter(r["label"] for r in rows)
    stats = {
        "rows": len(rows),
        "spatial_groups": len(groups),
        "labels": dict(labels),
        "groups_with_rework": len({r["group"] for r in rows if r["label"] == "rework"}),
    }
    if len(groups) < 2 or len(labels) < 2:
        return {**stats, "status": "insufficient independent groups or outcomes"}, None
    folds = {g: i % min(5, len(groups)) for i, g in enumerate(groups)}
    X = np.asarray([r["features"] for r in rows])
    y = np.asarray([r["label"] for r in rows])
    fold_ids = np.asarray([folds[r["group"]] for r in rows])
    scores = np.zeros(len(rows))
    fallbacks = []
    for fold in sorted(set(fold_ids)):
        train = fold_ids != fold
        if len(set(y[train])) < 2:
            scores[~train] = (np.count_nonzero(y[train] == "rework") + 1) / (int(train.sum()) + 2)
            fallbacks.append(int(fold))
        else:
            scores[~train] = (
                SoftmaxHead(classes, l2=2).fit(X[train], y[train]).predict_proba(X[~train])[:, 1]
            )
    for row, score, fold in zip(rows, scores, fold_ids, strict=True):
        row.update(fold=int(fold), held_out_score=float(score))
    baseline = top_quarter(rows, X[:, 0])
    result = {
        **stats,
        "status": "development replay only",
        "folds": len(set(fold_ids)),
        "single_class_fallback_folds": fallbacks,
        "baseline": baseline,
        "candidate": top_quarter(rows, scores),
        "expected_changes_random_order": baseline["reviewed"] * labels["rework"] / len(rows),
    }
    return result, SoftmaxHead(classes, l2=2).fit(X, y).to_json()


def lineage(inventory, receipts, origin):
    """Bind each shop's latest revision to exactly one root and one terminal proposal."""
    items = {r["itemId"]: r for r in inventory}
    if len(items) != len(inventory):
        raise ValueError("duplicate inventory item")
    docs, children = {}, {}
    for key, item in items.items():
        receipt = checked_receipt(receipts, key, origin)
        doc = receipt["document"]
        meta = doc["metadata"]["addr"]
        if not (
            fw._commercial_receipt(receipt, doc, origin)
            and item["receiptRevision"] == receipt["revision"] <= item["revision"]
            and all(
                item[k] == meta.get(k)
                for k in ("pfi", "roofGroup", "parentItemId", "set", "proposalId")
            )
        ):
            raise ValueError("commercial inventory mismatch for " + key)
        docs[key] = doc
        parent = item["parentItemId"]
        if parent:
            if parent not in items or parent in children:
                raise ValueError("missing parent or competing successors for " + key)
            children[parent] = key
    roots = [key for key, row in items.items() if not row["parentItemId"]]
    if len({items[k]["pfi"] for k in roots}) != len(roots):
        raise ValueError("multiple root proposals for the same address")
    paths, seen = [], set()
    for root in roots:
        path = [root]
        while path[-1] in children:
            parent, child = path[-1], children[path[-1]]
            if child in path:
                raise ValueError("commercial successor cycle")
            cm, pm = (docs[k]["metadata"]["addr"] for k in (child, parent))
            marks = {m["id"]: m for m in docs[parent]["annotations"]}
            parent_hash = fw.sha256(fw.canonical([marks[t] for t in pm["targetIds"]]))
            if not (
                all(
                    cm[k] == pm[k]
                    for k in ("pfi", "propertyId", "scope", "roofGroup", "sceneId", "base", "crop")
                )
                and cm["baselineProposalId"] == items[root]["proposalId"]
                and items[parent]["receiptRevision"]
                <= cm["parentRevision"]
                <= items[parent]["revision"]
                and cm["parentTargetHash"] == parent_hash
            ):
                raise ValueError("successor belongs to a different source or parent for " + child)
            path.append(child)
        seen.update(path)
        paths.append(path)
    if seen != set(items):
        raise ValueError("unreachable commercial proposals")
    return paths, docs


def review_question(address, depth, active_agent):
    if address.split(" ")[0] in {"79", "10/79A", "9/79B"} and "BRICE" in address:
        return "Check the numbered ground lot and a dated entrance or tenancy plan. Record unknown where an internal division cannot be seen."
    if address.startswith(("4/61 ", "5/61 ")):
        return "Trace the street-side canopy to its visible edge. Check the unit frontage separately against the numbered lot."
    if "MANCHESTER" in address and depth > 0:
        return "Check the rear extension, each detached piece and the street eave against the native photograph and the named lot."
    if depth > 0:
        return "Walk the revised street and rear eaves. Check shared edges, detached pieces and the named lot."
    if active_agent in {"uncertain", "needs_adjustment"}:
        return "Trace the visible eave first. Check which part belongs to this ground lot, flagging ambiguous edges or occupancy."
    return "Check the full visible roof, the numbered ground lot and any part of that lot omitted by the proposal."


def matches_published_roof_intersection(portion_doc, roof_doc):
    """Verify an additional lot against the original roof and registered lot in their shared source image."""
    portion, roof = (doc["metadata"]["addr"] for doc in (portion_doc, roof_doc))
    if portion.get("physicalProposalId") != roof["proposalId"]:
        return False
    frames = []
    for doc, meta in ((portion_doc, portion), (roof_doc, roof)):
        crop, source, base = meta["crop"], doc["source"], meta["base"]
        if (crop["sourceImageSha256"] != base["imageSha256"] or source["sceneId"] != meta["sceneId"]
                or (source["width"], source["height"]) != (crop["width"], crop["height"])
                or not (0 <= crop["x0"] < crop["x0"] + crop["width"] <= crop["sourceWidth"]
                        and 0 <= crop["y0"] < crop["y0"] + crop["height"] <= crop["sourceHeight"])):
            return False
        frames.append((source["sceneId"], base["imageSha256"], base["modelSignature"], crop["sourceWidth"], crop["sourceHeight"]))
    if frames[0] != frames[1]:
        return False
    lots = [a for a in portion_doc["annotations"] if a["labelId"] == REVIEW + "-lot"]
    proposals = [a for a in portion_doc["annotations"] if a["labelId"] == REVIEW + "-proposed"]
    if (not lots or not proposals or set(portion["targetIds"]) != {a["id"] for a in proposals}
            or any(not a["id"].startswith(f"lot-{portion['pfi']}-") or
                   a["properties"]["addr"].get("source") != "vicmap-property" for a in lots)):
        return False

    def in_source(doc, marks, label):
        crop = doc["metadata"]["addr"]["crop"]
        return translate(outline({**doc, "annotations": marks}, label), crop["x0"], crop["y0"])

    target = [a for a in roof_doc["annotations"] if a["id"] == portion["physicalTargetId"]]
    physical = in_source(roof_doc, target, "proposed")
    expected = physical.intersection(in_source(portion_doc, lots, "lot"))
    proposed = in_source(portion_doc, proposals, "proposed")
    # Allow only floating-point round trips through the two normalized crops, in square source pixels.
    return expected.area > 0 and expected.symmetric_difference(proposed).area <= 1e-6


def physical_roof_documents(inventory, portions, receipts, origin):
    """Bind a portion's physical parent and target to the independent roof publication."""
    roofs = {}
    for row in inventory:
        key = row["itemId"]
        receipt = checked_receipt(receipts, key, origin)
        doc = receipt["document"]
        meta = doc["metadata"]["addr"]
        if (
            key in roofs or not fw._commercial_receipt(receipt, doc, origin, fw.COMMERCIAL_PHYSICAL_FAMILY)
            or not row["receiptRevision"] == receipt["revision"] <= row["revision"]
            or any(row[field] != meta[field] for field in ("roofGroup", "set", "proposalId", "unitPfis", "targetIds"))
            or set(meta["targetIds"]) != {a["id"] for a in doc["annotations"] if a["labelId"] == REVIEW + "-proposed"}
        ):
            raise ValueError("unbound physical roof publication: " + key)
        roofs[key] = doc
    for key, doc in portions.items():
        portion = doc["metadata"]["addr"]
        if not (portion.get("physicalItemId") or portion.get("physicalTargetId")):
            continue
        parent_doc = roofs.get(portion.get("physicalItemId"))
        parent = parent_doc["metadata"]["addr"] if parent_doc else {}
        if (portion["roofGroup"] != parent.get("roofGroup")
                or portion.get("physicalTargetId") not in parent.get("targetIds", [])):
            raise ValueError("unbound physical roof for portion " + key)
        if "physicalProposalId" in portion:
            bound = matches_published_roof_intersection(doc, parent_doc)
        else:
            bound = portion["pfi"] in parent["unitPfis"]
        if not bound:
            raise ValueError("unbound physical roof for portion " + key)
    return roofs


def commercial_work(inventory, decisions, agents, paths, docs):
    items = {r["itemId"]: r for r in inventory}
    verified = [
        a for a in agents["reviews"] if a["itemId"] in items and a.get("provenanceVerified")
    ]
    current = defaultdict(list)
    for a in verified:
        if (
            a["current"]
            and not a["superseded"]
            and not a.get("annotationId")
            and a.get("source") == "agent:fieldwork"
            and a.get("humanApproval") is False
            and a.get("trainingEligible") is False
        ):
            current[a["itemId"]].append(a["decision"])
    human = {
        d["itemId"]: d
        for d in decisions["decisions"]
        if d["itemId"] in items and human_event(d, decisions["cursor"], decisions["origin"])
    }
    unbound = {
        d["itemId"]
        for d in decisions["decisions"]
        if d["itemId"] in items and d["itemId"] not in human
    }
    roofs_to_recheck = {
        d["itemId"]
        for d in decisions["decisions"]
        if d.get("family") == fw.COMMERCIAL_PHYSICAL_FAMILY
        and (
            d.get("unread") or d.get("conflict") or d.get("word") == "wrong"
            or any(
                change.get("geometry") or change.get("removed")
                or change.get("status") in {"rejected", "needs_adjustment"}
                for change in d.get("targetFeedback", {}).values()
            )
        )
    }
    rows = []
    for path in paths:
        key = path[-1]
        item, doc = items[key], docs[key]
        meta, source = doc["metadata"]["addr"], doc["source"]
        address = doc["title"] if meta.get("physicalItemId") else doc["title"].split(" · ")[-1]
        assessments = sorted(set(current[key]))
        agent = ", ".join(assessments)
        checked = human.get(key, {})
        parent_changed = any(
            human.get(p, {}).get("fieldwork", {}).get("humanRevision", 0)
            > docs[c]["metadata"]["addr"]["parentRevision"]
            for p, c in zip(path[:-1], path[1:], strict=True)
        )
        if unbound.intersection(path):
            human_state = "Resolve conflicting or unbound feedback"
        elif meta.get("physicalItemId") in roofs_to_recheck:
            human_state = "Recheck this portion against the changed shared roof"
        elif parent_changed:
            human_state = "Earlier human feedback needs reconciliation"
        elif checked.get("unread") or checked.get("conflict") or checked.get("exceptions"):
            human_state = "Resolve conflicting or unbound feedback"
        elif checked.get("allTargetGeometryChecked"):
            human_state = "All proposed portion components checked"
        elif checked:
            human_state = "Human feedback recorded, component check incomplete"
        else:
            human_state = "Awaiting human review"
        if len(assessments) > 1:
            agent = "mixed"
        rows.append(
            {
                "address": address,
                "pfi": item["pfi"],
                "property": meta["propertyId"],
                "roof_group": item["roofGroup"],
                "item": key,
                "original_item": path[0],
                "successors": len(path) - 1,
                "revision": item["revision"],
                "human_state": human_state,
                "human_word": checked.get("word"),
                "agent_assessment_on_this_version": agent or None,
                "question": meta.get("humanCheck") or review_question(address, len(path) - 1, agent),
                "url": link(REVIEW, key),
                "photo": decisions["origin"] + "/api/v1/assets/" + source["imageSha256"],
                "crop_sha256": source["imageSha256"],
            }
        )

    def priority(row):
        address = row["address"].split(" ")[0]
        return (
            row["human_state"] == "All proposed portion components checked",
            -row["successors"],
            address not in {"79", "4/61", "5/61", "36", "63"},
            row["agent_assessment_on_this_version"] not in {"needs_adjustment", "uncertain"},
            row["address"],
        )

    ordered = sorted(rows, key=priority)
    first, remaining, seen = [], [], set()
    for row in ordered:
        group = row["roof_group"]
        if group not in seen:
            first.append(row)
            seen.add(group)
        else:
            remaining.append(row)
    # Select a random address in every published group, independently of flags or human answers.
    audit = {}
    for row in sorted(
        rows, key=lambda r: digest(["commercial-photo-audit-v1", r["roof_group"], r["pfi"]])
    ):
        audit.setdefault(
            row["roof_group"],
            {
                k: row[k]
                for k in ("address", "pfi", "property", "roof_group", "photo", "crop_sha256")
            },
        )
    stats = {
        "original_set_items": sum(i["set"] == fw.COMMERCIAL_SET for i in inventory),
        "published_versions": len(inventory),
        "current_proposals": len(rows),
        "superseded": len(items) - len(rows),
        "physical_roof_groups": len(seen),
        "agent_assessments_all_versions": len(verified),
        "current_items_with_human_feedback": sum(r["item"] in human for r in rows),
        "current_items_with_human_verdict": sum(
            r["human_word"] in {"right", "wrong"} for r in rows
        ),
        "current_items_with_all_components_checked": sum(
            r["human_state"] == "All proposed portion components checked" for r in rows
        ),
        "known_statuses": dict(Counter(i["status"] for i in inventory)),
    }
    return first + remaining, list(audit.values()), stats


def csv_text(rows):
    handle = io.StringIO(newline="")
    if rows:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return handle.getvalue()


def checked_portions(queue, docs, decisions, scenes):
    events = {
        d["itemId"]: d
        for d in decisions["decisions"]
        if d.get("family") == fw.COMMERCIAL_FAMILY
        and human_event(d, decisions["cursor"], decisions["origin"])
    }
    collection = {"type": "FeatureCollection", "features": []}
    held = {}
    for row in queue:
        if row["human_state"] != "All proposed portion components checked":
            continue
        doc = docs[row["item"]]
        meta = doc["metadata"]["addr"]
        locate(doc, scenes, verify_pixels=True)
        model = scene_model(scenes, meta["sceneId"], meta["base"]["modelSignature"])
        try:
            feature = assessed_feature(
                row, docs[row["original_item"]], doc, events[row["item"]], model
            )
        except ValueError as error:
            held[row["item"]] = str(error)
            continue
        collection["features"].append(feature)
    props = [f["properties"] for f in collection["features"]]
    stats = {
        "checked_portions_scored": len(props),
        "scored_roof_groups": len({p["roof_group"] for p in props}),
        "held_for_reconciliation": held,
        "source": "Assisted component review on the named property",
    }
    for version in ("original", "latest"):
        stats[version] = {
            k: sum(p[version][k] for p in props) / len(props) if props else None
            for k in ("iou", "boundary_hausdorff_m")
        }
    return collection, stats


def write_photo(path, pixels):
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(pixels)
            tmp.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def photo_packet(folder, audit, queue, docs, scenes):
    by_pfi = {r["pfi"]: docs[r["item"]] for r in queue}
    lines = [
        "# Mooroolbark photo-first review",
        "",
        f"One address was drawn from each of the {len(audit)} shared roofs in the current batch. "
        "Use the original photograph to record visible front and rear eaves, detached sections and any area that cannot be seen. "
        "Record the visible roof separately from the share belonging to the named ground lot. An internal tenancy needs a plan or entrance evidence.",
        "",
        "Record your first judgment before opening the commercial review list. These buildings have already received assisted proposals.",
        "",
    ]
    for row in audit:
        pixels = original_crop(by_pfi[row["pfi"]], scenes)
        relative = Path("photos") / (str(row["pfi"]) + ".png")
        row["local_photo"] = str(relative)
        write_photo(folder / relative, pixels)
        lines.extend(
            [
                f"## {row['address'].title()}",
                "",
                f"Registered property {row['property']}.",
                "",
                f"![Original aerial photograph]({relative.as_posix()})",
                "",
            ]
        )
    atomic_text(folder / "photo-first.md", "\n".join(lines))


def run(
    pull,
    cursor,
    out,
    training=TRAIN,
    scenes=Path("data/scenes"),
    receipts=SYNC / REVIEW / "review/items",
    holdout=HOLDOUT,
    register=None,
):
    if not str(cursor).isdigit():
        raise ValueError("use a numeric Fieldwork cursor")
    sources = [
        read(pull / f"{name}-{cursor}.json")
        for name in ("decisions", "commercial-items", "agent-reviews")
    ]
    decisions, commercial, agents = sources
    origin = fw.DEFAULT_REMOTE_URL
    if not all(
        s.get("origin") == origin
        and s.get("projectId") == REVIEW
        and str(s["cursor"]) == str(cursor)
        for s in sources
    ):
        raise ValueError("pull files must bind the same Fieldwork origin, project and cursor")
    if (
        decisions.get("source") != "human:fieldwork"
        or agents.get("source") != "agent:fieldwork"
        or agents.get("trainingEligible") is not False
        or agents.get("humanApproval") is not False
    ):
        raise ValueError("wrong decision or assessment source")
    missing = set(decisions["missingItems"])
    unknown = set(decisions["unknownItems"])
    refused = [
        key
        for key in missing | unknown
        if key.startswith("commercial-")
        or (
            (receipts / (key + ".json")).exists()
            and read(receipts / (key + ".json")).get("family") in fw.COMMERCIAL_FAMILIES
        )
    ]
    if refused:
        raise ValueError("unreconciled commercial publication(s): " + ", ".join(sorted(refused)))
    paths, docs = lineage(commercial["items"], receipts, origin)
    roof_inventory = commercial.get("physicalRoofItems", [])
    physical = physical_roof_documents(roof_inventory, docs, receipts, origin)
    queue, audit, commercial_stats = commercial_work(
        commercial["items"], decisions, agents, paths, docs
    )
    portions, portion_stats = checked_portions(queue, docs, decisions, scenes)
    hold = read(holdout)
    protected_ids = set(hold["itemIds"]) | set(docs) | set(physical)
    train, hashes = clean_manifest(training)
    images, frames, historical, reserved_tiles = review_geography(train, training, scenes)
    protected_images, protected_crops = set(), []
    for item_id in sorted(protected_ids):
        doc = docs.get(item_id) or physical.get(item_id) or checked_receipt(receipts, item_id, origin)["document"]
        footprint, tiles = locate(doc, scenes)
        protected_crops.append(footprint)
        reserved_tiles.update(tiles)
        protected_images.update(
            (doc["source"]["sceneId"], doc["metadata"]["addr"]["base"]["imageSha256"])
        )
    protected = STRtree([*historical.geometries, *protected_crops])
    rows, counts = decision_rows(
        decisions,
        receipts,
        images,
        frames,
        protected,
        reserved_tiles,
        protected_ids,
        protected_images,
        scenes,
    )
    group_rows(rows)
    stats, fitted = replay(rows)
    for row in rows:
        del row["_footprint"]
    report = {
        "origin": origin,
        "project": REVIEW,
        "cursor": str(cursor),
        "protocol": PROTOCOL,
        "pull_content_sha256": {
            "human_decisions": digest(decisions["decisions"]),
            "agent_history": digest(agents["reviews"]),
            "commercial_inventory": digest(commercial["items"]),
            "physical_roof_inventory": digest(roof_inventory),
        },
        "implementation_sha256": {
            Path(module).name: fw.sha_file(module)
            for module in (
                __file__,
                fw.__file__,
                Path(__file__).with_name("fieldwork_batch.py"),
                Path(__file__).with_name("portion_feedback.py"),
                Path(__file__).with_name("commercial_acquisition.py"),
                Path(fw.__file__).with_name("structure_kinds_model.py"),
            )
        },
        "split_file_hashes": hashes,
        "protected_portion_manifest_sha256": fw.sha_file(holdout),
        "commercial": commercial_stats,
        "assisted_portion_measurements": portion_stats,
        "data": {
            "clean_training_frames": len(images),
            "machine_pseudo_outlines": len(train["annotations"]),
            "reserved_historical_frames": len(historical.geometries),
            "protected_benchmark_portions": hold["portionCount"],
            "protected_benchmark_items": len(hold["itemIds"]),
            "protected_commercial_versions": len(docs),
            "decisions_with_clear_whole_frame": sum(r["whole_frame_clear"] for r in rows),
            "decisions_with_clear_review_crop": len(rows),
            "distinct_reviewed_scenes": len({r["scene"] for r in rows}),
            "families": dict(Counter(r["family"] for r in rows)),
            "exclusions": counts,
        },
        "priority_trial": stats,
        "adoption": "Offline candidate only. Independent commercial geometry accuracy awaits human references.",
    }
    sites, pictures = None, {}
    if register is not None:
        old_images = {
            (im["scene_id"], im["sha256"])
            for ver in ("dataset-v1", "dataset-v2")
            for im in read(training / ver / "train.json")["images"]
        }
        sites, pictures, report["next_commercial_sites"] = acquire(
            register, {r["pfi"] for r in queue}, protected, frames, scenes, scene_model, old_images
        )
    version = digest([report, rows, queue, audit, fitted, portions, sites])[:16]
    folder = out / f"{cursor}-{version}"
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(
        folder / "decision-corpus.json",
        {"scope": PROTOCOL["target"], "cursor": str(cursor), "rows": rows},
    )
    atomic_json(
        folder / "candidate.json", {"offline_only": True, "features": FEATURES, "model": fitted}
    )
    atomic_text(folder / "commercial-review.csv", csv_text(queue))
    photo_packet(folder, audit, queue, docs, scenes)
    atomic_text(folder / "commercial-photo-audit.csv", csv_text(audit))
    atomic_json(folder / "human-checked-portions.geojson", portions)
    if sites is not None:
        atomic_json(folder / "next-commercial-sites.geojson", sites)
        for name, pixels in pictures.items():
            write_photo(folder / name, pixels)
        lines = [
            "# New commercial sites for annotation",
            "",
            "Trace the visible roof once for each shared building. Use the registered ground lots to record which part belongs to each unit. "
            "Record an unknown where the photo or tenancy evidence cannot establish a boundary. The accompanying GeoJSON contains registered land boundaries.",
            "",
            "| Address | Registered property | Original photo |",
            "| --- | --- | --- |",
        ]
        for feature in sites["features"]:
            p = feature["properties"]
            lines.append(
                f"| {p['address'].title()} | {p['registered_property']} | [Open photo]({p['photo']}) |"
            )
        atomic_text(folder / "next-commercial-sites.md", "\n".join(lines) + "\n")
    atomic_json(folder / "report.json", report)
    return folder, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pull", type=Path, required=True, help="Directory produced by fieldwork:review:pull"
    )
    parser.add_argument("--cursor", required=True)
    parser.add_argument(
        "--next-sites",
        action="store_true",
        help="Find additional named commercial ground lots with original photos for development annotation",
    )
    parser.add_argument("--out", type=Path, default=Path(".run/mooroolbark-review-learning"))
    args = parser.parse_args()
    folder, report = run(
        args.pull,
        args.cursor,
        args.out,
        register=(BASE / "current.sqlite") if args.next_sites else None,
    )
    print(
        json.dumps(
            {
                "folder": str(folder),
                "commercial": report["commercial"],
                "data": report["data"],
                "trial": report["priority_trial"],
                "next_sites": report.get("next_commercial_sites"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

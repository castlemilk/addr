"""Prepare a train-only roof review batch with links to existing Fieldwork items."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import scale
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ...scene_experiment import digest
from ...scene_focus import frame_polygon
from ...scene_training import atomic_json, atomic_text
from ...structure_kinds_model import SoftmaxHead
from ...training.pull_artefacts import DEFAULT_REMOTE_URL, Remote, _token
from .cases import GSD
from .roof_form_trial import FAMILIES, features

TRAIN = Path("data/reviews/eyes/training")
SYNC = Path("data/fieldwork-sync")
OUT = Path(".run/roof-fieldwork-20261120")
PROJECT = "mooroolbark"
REVIEW = "mooroolbark-review"
LANES = {
    "small": "Small candidate. Decide whether a roof is present and trace the eave if visible.",
    "neighbour": "Nearby proposals. Check whether the outlines cover separate roofs or one continuous roof.",
    "irregular": "Large irregular outline. Check setbacks, courtyard holes, overhangs and equipment.",
    "control": "Random comparison. Inspect the full eave and mark missed roofs elsewhere in the image.",
}


def read(path):
    return json.loads(path.read_bytes())


def link(project, item):
    return DEFAULT_REMOTE_URL + "/?" + urlencode({"project": project, "item": item})


def review_geography(train, directory, scenes):
    keys = ("sha256", "tile_group", "scene_id")
    images = train["images"]
    reserved_images = {}
    for ver in ("dataset-v1", "dataset-v2"):
        for split in ("val", "test"):
            reserved = read(directory / ver / (split + ".json"))["images"]
            reserved_images.update(
                {(im["scene_id"], im["sha256"], im["model_signature"]): im for im in reserved}
            )
            for key in keys:
                if {i[key] for i in images} & {i[key] for i in reserved}:
                    raise ValueError(f"Training review pool overlaps {ver}/{split} on {key}")
    if any(i["split"] != "train" or i["test_tiles_ignored"] for i in images):
        raise ValueError("Expected exclusively clean training frames")
    if any(
        a["provenance"] != "machine_pseudo" or a.get("boundary_reference")
        for a in train["annotations"]
    ):
        raise ValueError("Expected machine-only outlines for review")
    by_scene = {i["scene_id"]: i for i in images}
    if len(by_scene) != len(images):
        raise ValueError("Clean training pool has multiple records for one scene")
    frames = {}
    keyed = {(i["scene_id"], i["sha256"], i["model_signature"]): i for i in images}
    for key, im in (reserved_images | keyed).items():
        sid = im["scene_id"]
        frozen = scenes / sid / "models" / (im["model_signature"] + ".json")
        if frozen.exists():
            scene = read(frozen)
            if scene.get("model_signature", im["model_signature"]) != im["model_signature"]:
                raise ValueError("Frozen geographic frame signature differs for " + sid)
        else:
            scene = read(scenes / sid / "latest.json")
            if scene.get("model_signature") != im["model_signature"]:
                raise ValueError("Missing matching historical geographic frame for " + sid)
        if (scene["image_sha256"], scene["image_width"], scene["image_height"]) != (
            im["sha256"],
            im["width"],
            im["height"],
        ):
            raise ValueError("Geographic frame belongs to a different image for " + sid)
        p = frame_polygon(scene)
        if p is None or p.is_empty or not p.is_valid:
            raise ValueError("Missing geographic frame for " + sid)
        frames[key] = p
    captures = defaultdict(list)
    for key in reserved_images:
        captures[key[:2]].append(frames[key])
    held = STRtree([unary_union(versions) for versions in captures.values()])
    return (
        by_scene,
        {key[0]: frames[key] for key in keyed},
        held,
        {im["tile_group"] for im in reserved_images.values()},
    )


def isolated_images(train, directory, scenes):
    by_scene, frames, held, _ = review_geography(train, directory, scenes)
    isolated = {
        sid: frame
        for sid, frame in frames.items()
        if not len(held.query(frame, predicate="intersects"))
    }
    return by_scene, isolated, len(held.geometries)


def corner_handoffs(decisions, images, objects, receipts, isolated):
    """Identify scoped human confirmations with an addressable source object. Never assign labels."""
    rows, counts = [], Counter()
    for row in decisions:
        sid = row["sceneId"]
        if sid not in images:
            continue
        counts["on_train_scene"] += 1
        if (
            row["family"] != "corner"
            or row.get("word") != "right"
            or not row.get("geometryReviewed")
            or row.get("kind") != "building"
            or row.get("conflict")
            or row.get("exceptions")
            or len(row.get("objectIds", [])) != 1
        ):
            continue
        counts["confirmed_corner"] += 1
        oid = row["objectIds"][0]
        receipt = read(receipts / (row["itemId"] + ".json"))
        doc = receipt["document"]
        meta = doc["metadata"]["addr"]
        provenance = row["fieldwork"]
        im = images[sid]
        crop = meta.get("crop") or {}
        if not (
            receipt["origin"] == provenance["origin"] == DEFAULT_REMOTE_URL
            and doc["projectId"] == provenance["projectId"] == REVIEW
            and doc["id"] == provenance["itemId"] == row["itemId"]
            and provenance.get("source") == "human:fieldwork"
            and provenance.get("humanRevision")
            and meta["sceneId"] == sid
            and meta.get("objectIds") == [oid]
            and meta["proposedRingSha"] == row["proposedRingSha"]
            and meta["proposalId"] == row["proposalId"]
            and crop.get("sourceImageSha256") == im["sha256"]
            and (crop.get("sourceWidth"), crop.get("sourceHeight")) == (im["width"], im["height"])
        ):
            counts["binding_mismatch"] += 1
            continue
        if (sid, oid) not in objects:
            counts["unmatched_object"] += 1
            continue
        counts["clear_frame" if sid in isolated else "overlaps_reserved_frame"] += 1
        rows.append(
            {
                "scene": sid,
                "object": oid,
                "tile": im["tile_group"],
                "image_sha256": im["sha256"],
                "frame_overlaps_reserved": sid not in isolated,
                "proposal_ring_sha": row["proposedRingSha"],
                "item": row["itemId"],
                "human_revision": provenance["humanRevision"],
                "cursor": provenance["pullCursor"],
                "scope": "corner proposal",
                "url": link(REVIEW, row["itemId"]),
            }
        )
    return {"counts": dict(counts), "bound": rows, "status": "Awaiting transfer review"}


def unchecked(item):
    attrs = item.get("properties", {}).get("addr", {})
    return (
        item.get("labelId") == PROJECT + "-kind-building"
        and attrs.get("status") in ("candidate", "unreviewed")
        and not attrs.get("geometry_reviewed")
        and attrs.get("objectId") == item["id"]
    )


def same_frame(doc, im):
    s = doc.get("source") or {}
    return (
        doc.get("projectId") == PROJECT
        and doc.get("adapter") == "addr-scene"
        and doc.get("status") in ("unreviewed", "in_review")
        and not doc.get("metadata", {}).get("addr", {}).get("stale")
        and (s.get("sceneId"), s.get("imageSha256"), s.get("width"), s.get("height"))
        == (im["scene_id"], im["sha256"], im["width"], im["height"])
    )


def coco_polygon(a):
    def pairs(flat):
        return list(zip(flat[::2], flat[1::2], strict=True))

    if len(a["segmentation"]) != 1:
        return None
    p = Polygon(pairs(a["segmentation"][0]), [pairs(h) for h in a["holes"]])
    return p if not p.is_empty and p.is_valid and p.area > 0 else None


def order_key(ident):
    return hashlib.sha256(("fieldwork-roof-pilot-v1|" + ident).encode()).hexdigest()


def priorities(mirror, images, annotations, reviewed):
    pools = defaultdict(list)
    for doc in mirror["items"]:
        sid = doc.get("source", {}).get("sceneId")
        if sid in reviewed or sid not in images:
            continue
        im = images[sid]
        if not same_frame(doc, im):
            continue
        unreviewed = {a["id"] for a in doc["annotations"] if unchecked(a)}
        shapes = {a["object_id"]: coco_polygon(a) for a in annotations[sid]}
        tree = STRtree([p for p in shapes.values() if p is not None])
        for a in annotations[sid]:
            oid = a["object_id"]
            p = shapes[oid]
            if oid not in unreviewed or p is None:
                continue
            x0, y0, x1, y1 = p.bounds
            if min(x0, y0, im["width"] - x1, im["height"] - y1) < 2:
                continue
            row = {
                "scene": sid,
                "item": doc["id"],
                "object": oid,
                "tile": im["tile_group"],
                "image_sha256": im["sha256"],
                "image_id": im["id"],
                "annotation_id": a["id"],
                "width": im["width"],
                "height": im["height"],
                "area_m2": a["area_m2"],
                "score": a["detector_score"],
            }
            tie = order_key(sid + "|" + oid)
            pools["control"].append((0, order_key(sid) + tie, row))
            if a["area_m2"] <= 35:
                pools["small"].append((a["detector_score"], tie, row))
            neighbours = tree.query(p, predicate="dwithin", distance=1.5 / im["pixel_size_m"])
            if len(neighbours) > 1:
                pools["neighbour"].append((-len(neighbours), tie, row))
            if a["area_m2"] >= 180 and (p.interiors or a["rectilinearity"] < 0.75):
                pools["irregular"].append((a["rectilinearity"] - int(bool(p.interiors)), tie, row))
    return {k: sorted(v, key=lambda entry: entry[:2]) for k, v in pools.items()}


def bound_annotation(doc, im, a):
    if not same_frame(doc, im):
        return None
    target = next((v for v in doc["annotations"] if v["id"] == a["object_id"]), None)
    if not target or not unchecked(target):
        return None
    g = target["geometry"]
    if g.get("type") != "Polygon":
        return None
    p = scale(shape(g), xfact=im["width"], yfact=im["height"], origin=(0, 0))
    q = coco_polygon(a)
    if q is None or not p.is_valid or p.is_empty or p.intersection(q).area / p.union(q).area < 0.85:
        return None
    return g


def suggest_form(path, im, geometry, head):
    # The city model measures texture at 20 cm per pixel. Align the sampling grid and keep the native GSD.
    ratio = im["pixel_size_m"] / GSD
    size = (round(im["width"] * ratio), round(im["height"] * ratio))
    with Image.open(path) as src:
        rgb = np.array(src.convert("RGB"))
    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    p = scale(shape(geometry), xfact=size[0], yfact=size[1], origin=(0, 0))
    x = features(rgb, p)
    if x is None:
        return {"status": "insufficient interior pixels", "family": None}
    values = head.predict_proba(x[None, :])[0]
    return {
        "status": "unverified suggestion",
        "family": head.classes[int(values.argmax())],
        "raw_scores": dict(zip(head.classes, values.round(4).tolist(), strict=True)),
    }


def run(args):
    clean = args.train / "dataset-v2-trainclean"
    train = read(clean / "train.json")
    manifest = read(clean / "manifest.json")
    train_sha = digest(clean / "train.json")
    if train_sha != manifest["files"]["train.json"] or not manifest["disjointness_ok"]:
        raise ValueError("Training data failed its manifest checks")
    pull = read(args.decisions)
    if (
        pull["origin"] != DEFAULT_REMOTE_URL
        or pull["projectId"] != REVIEW
        or pull["source"] != "human:fieldwork"
    ):
        raise ValueError("Expected human decisions from the hosted roof review project")
    images, isolated, reserved_count = isolated_images(train, args.train, args.scenes)
    objects = {(a["scene_id"], a["object_id"]): a for a in train["annotations"]}
    by_scene = defaultdict(list)
    for (sid, _), a in objects.items():
        by_scene[sid].append(a)
    prior = {r["sceneId"] for r in pull["decisions"]}
    mirror = read(args.sync / PROJECT / "mirror.json")
    if mirror["origin"] != DEFAULT_REMOTE_URL or mirror["projectId"] != PROJECT:
        raise ValueError("Unexpected Fieldwork scene mirror")
    handoffs = corner_handoffs(
        pull["decisions"], images, objects, args.sync / REVIEW / "review/items", isolated
    )
    pools = priorities(mirror, {sid: images[sid] for sid in isolated}, by_scene, prior)
    snapshots = args.out / "items"
    snapshots.mkdir(parents=True, exist_ok=True)
    remote = (
        Remote(DEFAULT_REMOTE_URL, _token(DEFAULT_REMOTE_URL), timeout=25)
        if args.verify_live
        else None
    )
    verified, used = {}, set()
    head = (
        SoftmaxHead.from_json(read(args.form_model)["models"]["aerial"])
        if args.form_model
        else None
    )
    if head and head.classes != list(FAMILIES):
        raise ValueError("Unexpected roof-form classes")
    rows = []
    selected_frames = []
    for lane in LANES:
        selected = 0
        for _, _, row in pools.get(lane, []):
            if row["tile"] in used:
                continue
            sid, item = row["scene"], row["item"]
            if any(isolated[sid].intersects(p) for p in selected_frames):
                continue
            path = snapshots / (item + ".json")
            if item not in verified:
                if remote:
                    doc = remote.rpc("GetItem", {"id": item})["item"]
                    if doc["id"] != item:
                        raise ValueError("Wrong item returned by Fieldwork")
                    atomic_json(
                        path,
                        {
                            "origin": DEFAULT_REMOTE_URL,
                            "verified_at": datetime.now(UTC).isoformat(),
                            "item": doc,
                        },
                    )
                if not path.exists():
                    raise ValueError(
                        f"Missing hosted item snapshot {item}. Run with --verify-live first."
                    )
                snapshot = read(path)
                if snapshot["origin"] != DEFAULT_REMOTE_URL or snapshot["item"]["id"] != item:
                    raise ValueError("Unexpected saved item snapshot")
                verified[item] = snapshot
            snapshot = verified[item]
            doc = snapshot["item"]
            geom = bound_annotation(doc, images[sid], objects[sid, row["object"]])
            if geom is None:
                continue
            image_path = clean / images[sid]["file_name"]
            if digest(image_path) != row["image_sha256"]:
                raise ValueError("Training image changed for " + sid)
            form = None
            if head and lane != "control":
                form = suggest_form(image_path, images[sid], geom, head)
            rows.append(
                {
                    **row,
                    "lane": lane,
                    "url": link(PROJECT, item),
                    "parent_revision": doc["revision"],
                    "verified_at": snapshot["verified_at"],
                    "geometry_normalized": geom,
                    "native_gsd_m": images[sid]["pixel_size_m"],
                    "form_proposal": form,
                    "status": "machine proposal for human review",
                }
            )
            selected += 1
            used.add(row["tile"])
            selected_frames.append(isolated[sid])
            if selected == args.per_lane:
                break
        if selected < args.per_lane:
            raise ValueError(f"Only {selected} verified sites available for {lane}")
    atomic_json(args.out / "corner-handoffs.json", handoffs)
    atomic_json(
        args.out / "review-batch.json",
        {
            "origin": DEFAULT_REMOTE_URL,
            "project": PROJECT,
            "train_sha256": train_sha,
            "human_decisions_sha256": digest(args.decisions),
            "cursor": pull["cursor"],
            "lanes": LANES,
            "isolated_training_frames": len(isolated),
            "reserved_frames_checked": reserved_count,
            "form_model_sha256": digest(args.form_model) if head else None,
            "rows": rows,
        },
    )
    md = [
        "# Roof review batch",
        "",
        f"{len(rows)} native images on {len(used)} training tiles. "
        "Open the Fieldwork scene and select the object ID in the table. Each link opens an existing machine proposal. "
        "Check the original aerial, record the object decision and mark geometry reviewed only for the scope you inspected.",
        "",
        f"Prepared against Fieldwork review cursor {pull['cursor']}. The camera frame and candidate were checked against the hosted item revision shown below.",
        "",
        "Roof forms are unverified AI suggestions. A reviewer may select mixed, other or unresolved. The random comparison has no form suggestion.",
        "",
        "| Task | Fieldwork scene | Object ID | Revision | Suggested form |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for r in rows:
        suggested = (r["form_proposal"] or {}).get("family") or "—"
        md.append(
            f"| {r['lane'].title()} | [{r['scene']}]({r['url']}) | `{r['object']}` | {r['parent_revision']} | {suggested} |"
        )
    md.extend(["", "## Review prompts", ""] + [f"- **{k.title()}**. {v}" for k, v in LANES.items()])
    atomic_text(args.out / "review-batch.md", "\n".join(md) + "\n")
    print(
        json.dumps(
            {
                "sites": len(rows),
                "tiles": len(used),
                "first": rows[0]["url"],
                "corner_handoffs": len(handoffs["bound"]),
                "counts": handoffs["counts"],
                "cursor": pull["cursor"],
            }
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--decisions", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--train", type=Path, default=TRAIN)
    cli.add_argument("--scenes", type=Path, default=Path("data/scenes"))
    cli.add_argument("--sync", type=Path, default=SYNC)
    cli.add_argument("--per-lane", type=int, default=6)
    cli.add_argument(
        "--form-model",
        type=Path,
        help="Offer the city roof-form model on targeted items and withhold it on comparison scenes",
    )
    cli.add_argument(
        "--verify-live",
        action="store_true",
        help="Refresh selected item revisions from the hosted Fieldwork",
    )
    args = cli.parse_args()
    if args.per_lane < 1:
        cli.error("--per-lane must be positive")
    run(args)

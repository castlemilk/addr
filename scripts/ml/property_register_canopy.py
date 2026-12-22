"""Per-property canopy observations from one registered, completed scan per mapped surface."""

import hashlib
import json
import math
import re

from shapely import STRtree
from shapely.geometry import box, mapping

from .scene_confidence import geographic
from .scene_lot_tags import DESIGN
from .scene_recapture import content_signature

SCHEMA = """
CREATE TABLE canopy_scene(id TEXT PRIMARY KEY, image_sha TEXT NOT NULL, model_signature TEXT NOT NULL);
CREATE TABLE canopy(scene TEXT REFERENCES canopy_scene, object_id TEXT, geometry TEXT NOT NULL,
                    PRIMARY KEY(scene,object_id)) WITHOUT ROWID;
CREATE TABLE canopy_scan(surface INTEGER PRIMARY KEY REFERENCES surface, scene TEXT NOT NULL REFERENCES canopy_scene, coverage REAL);
CREATE TABLE canopy_view(surface INTEGER REFERENCES surface, scene TEXT REFERENCES canopy_scene, coverage REAL,
                         crowns INTEGER NOT NULL, centres INTEGER NOT NULL, PRIMARY KEY(surface,scene)) WITHOUT ROWID;
CREATE TABLE canopy_overlap(surface INTEGER REFERENCES canopy_scan, scene TEXT, object_id TEXT, share REAL, centred INTEGER,
                            PRIMARY KEY(surface,scene,object_id), FOREIGN KEY(scene,object_id) REFERENCES canopy) WITHOUT ROWID;
"""


def registered_frames(root):
    for path in sorted((root / "data/scenes").glob("*/latest.json")):
        sid = path.parent.name
        if sid.startswith("qa_") or not re.fullmatch(r"[a-zA-Z0-9_-]+", sid):
            continue
        scene = json.loads(path.read_text())
        if (
            scene.get("id") != sid
            or not scene.get("model_signature")
            or scene["model_signature"] != content_signature(scene)
        ):
            continue
        if not re.fullmatch(r"[a-f0-9]{64}", scene.get("image_sha256", "")):
            continue
        # Bind the crowns to the actual current snapshot and original registered image.
        image = path.parent / f"{scene['image_sha256']}.png"
        if not image.is_file():
            continue
        with image.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != scene["image_sha256"]:
                continue
        bounds = (scene.get("region") or {}).get("bounds")
        if (
            not bounds
            or len(bounds) != 4
            or not scene.get("pixel_to_meters")
            or not scene.get("centroid")
        ):
            continue
        w, h = scene["image_width"], scene["image_height"]
        frame = geographic({"ring": [[0, 0], [w, 0], [w, h], [0, h]]}, scene)
        expected = box(*bounds)
        if (
            frame.is_empty
            or not frame.is_valid
            or frame.intersection(expected).area < 0.99 * frame.union(expected).area
        ):
            continue
        transform = scene["pixel_to_meters"]
        resolution = max(
            math.hypot(*transform[0]),
            math.hypot(*transform[1]),
            float(scene["region"].get("native_meters_per_pixel") or 0),
        )
        if math.isfinite(resolution) and resolution > 0:
            yield scene, frame, resolution


def registered_scans(root, frames=None):
    for scene, frame, resolution in registered_frames(root) if frames is None else frames:
        # Some older captures use [] for an empty scan catalogue. Only a
        # completed tree scan can establish a measured zero.
        scans = scene.get("scans")
        trees_scan = scans.get("tree") if isinstance(scans, dict) else None
        if not isinstance(trees_scan, dict) or trees_scan.get("status") != "complete":
            continue
        if not isinstance(scene.get("objects"), list):
            continue
        trees = []
        for obj in scene["objects"]:
            if obj.get("kind") != "tree" or obj.get("status") in ("rejected", "superseded"):
                continue
            if not obj.get("ring") or not obj.get("id"):
                break
            crown = geographic(obj, scene)
            if not crown.is_valid or crown.area <= 0:
                break
            trees.append((obj["id"], crown))
        else:
            yield (
                scene["id"],
                scene["image_sha256"],
                scene["model_signature"],
                frame,
                trees,
                resolution,
            )


def index_canopy(db, props, root, scans=None):
    if scans is None:
        scans = list(registered_scans(root))
    if not scans:
        return
    frame_tree = STRtree([s[3] for s in scans])
    crown_trees = [STRtree([c for _, c in s[4]]) for s in scans]
    for sid, image, signature, _, crowns, _ in scans:
        db.execute("INSERT INTO canopy_scene VALUES (?,?,?)", (sid, image, signature))
        db.executemany(
            "INSERT INTO canopy VALUES (?,?,?)",
            ((sid, oid, json.dumps(mapping(g), separators=(",", ":"))) for oid, g in crowns),
        )
    addressed = db.execute(
        "SELECT DISTINCT p.surface FROM record r JOIN json_each(r.property_ids) keys JOIN property p ON p.id=keys.value WHERE json_array_length(r.property_ids)=1"
    )
    for (surface,) in addressed:
        g = props.shapes[surface]
        choices = []
        for raw in frame_tree.query(g, predicate="intersects"):
            i = int(raw)
            sid, _, _, frame, trees, resolution = scans[i]
            coverage = (
                1.0 if frame.covers(g) else min(frame.intersection(g).area / g.area, 0.999999999)
            )
            if coverage <= 0:
                continue
            overlaps = []
            for hit in crown_trees[i].query(g, predicate="intersects"):
                oid, crown = trees[int(hit)]
                share = min(1.0, g.intersection(crown).area / crown.area)
                if share >= DESIGN["lot_share_min"]:
                    overlaps.append((surface, sid, oid, share, int(g.covers(crown.centroid))))
            db.execute(
                "INSERT INTO canopy_view VALUES (?,?,?,?,?)",
                (surface, sid, coverage, len(overlaps), sum(row[-1] for row in overlaps)),
            )
            rank = (coverage, -resolution, -g.centroid.distance(frame.centroid), sid)
            choices.append((rank, overlaps))
        if choices:
            (coverage, _, _, sid), overlaps = max(choices, key=lambda choice: choice[0])
            db.execute("INSERT INTO canopy_scan VALUES (?,?,?)", (surface, sid, coverage))
            db.executemany("INSERT INTO canopy_overlap VALUES (?,?,?,?,?)", overlaps)

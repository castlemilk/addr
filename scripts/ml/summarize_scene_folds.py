"""Count outcomes against the same source captures and check the retained graph identities."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from . import scene_roof_network as network
from .query_scene_folds import query
from .roof_network_portfolio import recipe_hash
from .scene_training import atomic_json, atomic_text


def tally(captures):
    counts = Counter()
    counts["captures"] = len(captures)
    statuses, forms, seeded = Counter(), Counter(), Counter()
    for scene in captures:
        counts.update(scene["counts"])
        statuses.update(scene["statuses"])
        forms.update(scene["movingFamilies"])
        seeded.update(scene["outlineOnly"])
    return {"counts": dict(counts), "statuses": dict(statuses), "movingFamilies": dict(forms), "outlineOnly": dict(seeded)}


def check_geometry(obj, before, after, gsd):
    """Check the serialized drawings independently of the fitter, including rounding at junctions."""
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    old = [LineString(r["points"]) for r in before]
    new = [LineString(r["points"]) for r in after]
    vertices = {}
    for previous, revised in zip(old, new, strict=True):
        for a, b in zip(previous.coords, revised.coords, strict=True):
            if b != vertices.setdefault(a, b):
                raise ValueError("An originally shared roof vertex was split")
        if revised.length < previous.length * 0.8 - 0.00001:
            raise ValueError("An optical move collapsed a fold")
        if (revised.difference(roof).length - previous.difference(roof).length) * gsd > 0.08001:
            raise ValueError("A proposed fold extended beyond the roof")
    for i, a in enumerate(new):
        for j, b in enumerate(new[:i]):
            if old[i].distance(old[j]) <= 0.000002 and a.distance(b) > 0.000003:
                raise ValueError("A contact between folds was lost")
            if a.crosses(b) and not old[i].crosses(old[j]):
                crossing = a.intersection(b)
                if min(crossing.distance(a.boundary), crossing.distance(b.boundary)) > 0.000003:
                    raise ValueError("A new crossing appeared between folds")


def summary(data, previous=None, moves=None):
    captures = []
    documents = []
    moved = []
    recipe = recipe_hash()
    replay, transitions, prior_recipes = Counter(), Counter(), set()
    for latest in sorted((data / "scenes").glob("*/latest.json")):
        raw = latest.read_bytes()
        scene = json.loads(raw)
        results = json.loads((data / "roof-network" / scene["id"] / (scene["model_signature"] + ".json")).read_bytes())
        identity = results["identity"]
        expected = {"version": network.VERSION, "scene": scene["id"], "signature": scene["model_signature"],
                    "image": scene["image_sha256"], "snapshotSha256": hashlib.sha256(raw).hexdigest(), "recipe": recipe}
        if identity != expected:
            raise ValueError(f"Stale batch result for {scene['id']}")
        objects = {o["id"]: o for o in scene["objects"] if o["kind"] == "building"}
        if set(objects) != set(results["objects"]):
            raise ValueError(f"Capture has missing or extra objects: {scene['id']}")
        if previous is not None:
            prior = json.loads((previous / scene["id"] / (scene["model_signature"] + ".json")).read_bytes())
            if (any(prior["identity"][k] != identity[k] for k in ("scene", "signature", "image", "snapshotSha256"))
                    or set(prior["objects"]) != set(objects)):
                raise ValueError("Earlier batch belongs to a different inventory")
            prior_recipes.add(prior["identity"]["recipe"])
            for oid, new in results["objects"].items():
                old = prior["objects"][oid]
                replay["observations"] += 1
                replay["identicalResults"] += old == new
                geometry = ("before", "revised", "junctions", "hipCandidates", "hipAlternatives")
                replay["changedDrawings"] += any(old.get(k) != new.get(k) for k in geometry)
                if old["status"] != new["status"]:
                    transitions[old["status"] + " to " + new["status"]] += 1
        statuses, forms, seeded, counts = Counter(), Counter(), Counter(), Counter()
        matrix, gsd = network.grid(scene)
        packet_directory = data / "roof-network-evidence" / scene["id"] / scene["model_signature"]
        packets = {p.stem: p for p in packet_directory.glob("*.json")}
        if set(packets) - set(objects):
            raise ValueError("Document packet references an object outside the signed scene")
        for oid, row in results["objects"].items():
            if oid in packets:
                row = query(data, scene["id"], oid, scene["model_signature"])
                documents.append({"scene": scene["id"], "object": oid, "signature": scene["model_signature"],
                                  "packetSha256": hashlib.sha256(packets[oid].read_bytes()).hexdigest(),
                                  "status": row["contextStatus"], "decisions": row.get("contextDecisions", [])})
            obj = objects[oid]
            status = row["status"]
            counts["observations"] += 1
            statuses[status] += 1
            baseline = bool(network.machine_lines(obj, matrix))
            drawn = bool(row.get("before"))
            if not (obj.get("roof_lines") or obj.get("roof_parts") or obj.get("roof_annotation")):
                seeded[status] += 1
            counts["allSavedDrawingsBefore"] += baseline
            counts["allAvailableDrawingsAfter"] += baseline or drawn
            counts["fullFrameSavedDrawingsBefore"] += baseline and status != "needs_wider_image"
            counts["fullFrameAvailableDrawingsAfter"] += (baseline or drawn) and status != "needs_wider_image"
            counts["reviewedDrawings"] += drawn
            counts["newDrawings"] += drawn and not baseline
            counts["hipSuggestions"] += len(row.get("hipCandidates", [])) + len(row.get("hipAlternatives", []))
            if status == "optical_fit":
                forms[row["family"]] += 1
                before, after = row["before"], row["revised"]
                if [(a["id"], a["kind"]) for a in before] != [(a["id"], a["kind"]) for a in after]:
                    raise ValueError("The optical fit lost or retyped a fold")
                check_geometry(obj, before, after, gsd)
                counts["verifiedMovedDrawings"] += 1
                distance = max(np.linalg.norm(np.asarray(a["points"]) - b["points"], axis=1).max()
                               for a, b in zip(before, after, strict=True)) * gsd
                if not (0.01 < distance <= 0.80001 and abs(row["maximumMoveM"] - distance) < 0.0001):
                    raise ValueError("Optical move outside the source-bound tolerance")
                if moves is not None:
                    moved.append((scene["id"], oid, scene["model_signature"], row["family"], len(after),
                                  row["maximumMoveM"], f"http://127.0.0.1:3008/scenes?scene={scene['id']}&object={oid}&layer=model"))
        captures.append({"scene": scene["id"], "counts": counts, "statuses": statuses, "movingFamilies": forms, "outlineOnly": seeded})
    report = {"version": network.VERSION, "recipe": recipe, "allCaptures": tally(captures), "registeredDocuments": documents,
              "mooroolbarkTiles": tally([r for r in captures if r["scene"].startswith("mooroolbark-")])}
    if previous is not None:
        report["replay"] = {**replay, "priorRecipes": sorted(prior_recipes), "changedStatuses": dict(transitions)}
    if moves is not None:
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(("scene", "roof_object", "evaluated_model_signature", "roof_family", "typed_lines", "largest_move_m", "scene_review"))
        writer.writerows(moved)
        moves.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(moves, buffer.getvalue())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, help="Compare with an independent earlier pass on this inventory")
    p.add_argument("--moves", type=Path, help="Write the moved roof worklist with links to Scenes")
    args = p.parse_args()
    result = summary(args.data, args.previous, args.moves)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, result)

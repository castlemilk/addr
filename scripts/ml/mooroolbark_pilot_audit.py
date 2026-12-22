"""Freeze blind audit predictions and compare them to independently drawn, same-photo dwelling eaves."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from shapely import distance
from shapely.affinity import affine_transform, scale, translate
from shapely.geometry import Polygon, box, mapping, shape

from . import fieldwork_review as fw
from .mooroolbark_register import BASE
from .mooroolbark_roof_matcher import px_geometry, read, source_model
from .mooroolbark_support import overlap
from .review_edit_diffs import boundary_samples
from .scene_training import atomic_json, atomic_text
from .segmentation import iter_polygons

OUTCOME_PREFIX = "roof audit = "
NO_DWELLING = {"no dwelling on open land", "no dwelling on reserve", "common access only"}


def audit_words(notes):
    lines = (line.strip().casefold() for line in (notes or "").splitlines())
    return [line[len(OUTCOME_PREFIX) :] for line in lines if line.startswith(OUTCOME_PREFIX)]


def human_site_outcome(entry, marks):
    """A reviewer enters an explicit site outcome in the ordinary Fieldwork item notes."""
    document = entry["document"]
    words = audit_words(document.get("notes"))
    if not words:
        return None
    actor = entry["fieldwork"]

    def credited(who):
        return who in fw.SHARED_ACTORS or (
            isinstance(who, str) and who.startswith("user:") and bool(who[5:])
        )

    if (
        "originalItemNotes" not in entry
        or audit_words(entry["originalItemNotes"])
        or actor.get("source") != "human:fieldwork"
        or not credited(actor.get("actor"))
        or not actor.get("changeActors")
        or not all(credited(who) for who in actor["changeActors"])
        or actor.get("itemId") != entry["itemId"]
        or actor.get("origin") != fw.DEFAULT_REMOTE_URL
        or actor.get("projectId") != document["projectId"]
        or not isinstance(entry.get("receiptRevision"), int)
        or not 0 < entry["receiptRevision"] < actor["humanRevision"] <= actor.get("revision", 0)
    ):
        return "outcome_provenance_check"
    if document.get("status") != "approved":
        return "awaiting_confirmation"
    if len(words) != 1:
        return "scope_check"
    if words[0] in {"shared allocation unresolved", "insufficient evidence"}:
        return "human_unresolved"
    if words[0] not in NO_DWELLING or marks:
        return "scope_check"
    return "confirmed_no_individual_dwelling"


def in_crop(geometry, model, x, y):
    # Keep all predicted area so an overextended outline is penalised in the union.
    if geometry is None:
        return None
    return mapping(translate(px_geometry(shape(geometry), model), -x, -y))


def freeze(queue, machine, directory, root=Path(".")):
    record = read(machine)
    if record["queue_sha256"] != fw.sha_file(queue):
        raise ValueError("Queue has changed")
    rows = {r["address_pfi"]: r for r in record["results"]}
    cases = {}
    with (
        queue.open(newline="") as stream,
        closing(
            sqlite3.connect(
                (root / BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as db,
    ):
        for r in csv.DictReader(stream):
            if not r["review_role"].startswith("photo-first"):
                continue
            pfi = int(r["address_pfi"])
            result = rows[pfi]
            model = source_model(root, r)
            crop = [int(r["crop_" + k]) for k in ("x", "y", "width", "height")]
            photo_path = root / r["original_photo"]
            if (
                result["photo"] != model["image_sha256"]
                or fw.sha_file(photo_path) != result["photo"]
            ):
                raise ValueError("Original audit photograph changed")
            before = None
            if result["baseline_aerial"]:
                stored = db.execute(
                    "SELECT geometry FROM aerial WHERE id=?", (result["baseline_aerial"],)
                ).fetchone()
                if not stored:
                    raise ValueError("Missing original address outline")
                before = json.loads(stored[0])
            x, y, w, h = crop

            cases["residential-roof-" + str(pfi)] = {
                "pfi": pfi,
                "batch": int(r["batch"]),
                "property": r["property_id"],
                "scene": r["original_scene"],
                "frame": model["image_sha256"],
                "pixel_axes_m": model["pixel_to_meters"][:2],
                "crop": crop,
                "crop_sha256": fw.sha256(fw.crop_png(photo_path, (x, y, w, h))),
                "earlier": in_crop(before, model, x, y),
                "matcher": in_crop(result["geometry"], model, x, y),
            }
    if not cases:
        raise ValueError("No photo-first cases in this queue")
    ledger = {
        "version": 1,
        "machine_sha256": fw.sha_file(machine),
        "queue_sha256": fw.sha_file(queue),
        "cases": cases,
    }
    raw = fw.canonical(ledger)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("audit-" + fw.sha256(raw) + ".json")
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Existing frozen audit ledger is damaged")
    if not path.exists():
        atomic_text(path, raw.decode("utf-8"))
    print(path)
    return path


def reviewed_eave(case, entry, project):
    """Only a new human-confirmed main roof on a clean original qualifies. Ambiguous components need adjudication."""
    if entry is None:
        return "awaiting_upload", None
    d = entry["document"]
    meta, actor = d["metadata"]["addr"], entry["fieldwork"]
    c = meta["crop"]
    if (
        d["projectId"] != project
        or meta["pfi"] != case["pfi"]
        or meta["propertyId"] != case["property"]
        or meta["sceneId"] != case["scene"]
        or c["sourceImageSha256"] != case["frame"]
        or [c["x0"], c["y0"], c["width"], c["height"]] != case["crop"]
        or d["source"]["image"]["sha256"] != case["crop_sha256"]
        or entry["originalRoofs"]
        or meta.get("worklist") != "independent-roof-audit"
        or meta.get("targetIds")
    ):
        return "different_source_or_task", None
    if (
        not actor.get("humanRevision")
        or not entry.get("lastEventMatches")
        or not actor.get("actor")
        or actor["actor"].startswith("agent:")
    ):
        return "awaiting_human", None
    # A reviewer selects the existing 'Proposed' label for the main dwelling. Additional covers use 'Context'.
    marks = [
        mark
        for mark in d["annotations"]
        if mark["labelId"] == project + "-proposed"
        and not mark.get("properties", {}).get("addr", {}).get("overrides", {}).get("removed")
    ]
    outcome = human_site_outcome(entry, marks)
    if outcome is not None:
        return outcome, None
    if len(marks) != 1:
        return "scope_check", None
    a = marks[0]
    props = a.get("properties", {}).get("addr", {})
    updates = props.get("overrides", {})
    if (
        updates.get("removed")
        or updates.get("status", props.get("status")) != "confirmed"
        or not updates.get("geometry_reviewed", props.get("geometry_reviewed"))
    ):
        return "awaiting_confirmation", None
    if updates.get("ring"):
        g = Polygon(updates["ring"], updates.get("holes", []))
    else:
        g = scale(shape(a["geometry"]), c["width"], c["height"], origin=(0, 0))
    if (
        g.geom_type != "Polygon"
        or not g.is_valid
        or g.area <= 0
        or not box(0, 0, c["width"], c["height"]).buffer(0.001).covers(g)
    ):
        return "geometry_check", None
    return "confirmed_main_roof", g


def boundary_agreement(proposal, reference, axes):
    """Measure both directions along the full outer eaves and holes in local metres."""
    (a, d), (b, e) = axes
    matrix = [a, b, d, e, 0, 0]
    target = affine_transform(reference, matrix)
    if proposal is None:
        return {
            "f1_within_0_5m": 0.0,
            "mean_error_m": None,
            "p90_error_m": None,
            "missed_m2": target.area,
            "extra_m2": 0.0,
        }
    fit = affine_transform(proposal, matrix)

    def distances(source, dest):
        points = np.concatenate([boundary_samples(polygon) for polygon in iter_polygons(source)])
        return distance(points, dest.boundary)

    forward, reverse = distances(fit, target), distances(target, fit)
    precision, recall = np.mean(forward <= 0.5), np.mean(reverse <= 0.5)
    all_distances = np.concatenate([forward, reverse])
    return {
        "f1_within_0_5m": float(2 * precision * recall / (precision + recall))
        if precision + recall
        else 0.0,
        "mean_error_m": float(all_distances.mean()),
        "p90_error_m": float(np.percentile(all_distances, 90)),
        "missed_m2": target.difference(fit).area,
        "extra_m2": fit.difference(target).area,
    }


def score(path, pull_path, output):
    if path.name != "audit-" + fw.sha_file(path) + ".json":
        raise ValueError("Frozen audit ledger checksum mismatch")
    ledger, pulled = read(path), read(pull_path)
    if (
        ledger["version"] != 1
        or pulled["projectId"] != fw.DEFAULT_PROJECT
        or pulled["origin"] != fw.DEFAULT_REMOTE_URL
    ):
        raise ValueError("Different ledger version or Fieldwork project")
    entries = {row["itemId"]: row for row in pulled["roofs"]}
    rows = []
    for key, case in ledger["cases"].items():
        status, ref = reviewed_eave(case, entries.get(key), pulled["projectId"])
        row = {"item": key, "batch": case["batch"], "status": status}
        if status == "confirmed_no_individual_dwelling":
            for label in ("earlier", "matcher"):
                row[label + "_assignment"] = (
                    "assigned_on_no_dwelling" if case[label] is not None else "correctly_withheld"
                )
        if ref is not None:
            for label in ("earlier", "matcher"):
                proposal = case[label]
                row[label + "_assigned"] = proposal is not None
                geometry = shape(proposal) if proposal is not None else None
                row[label + "_iou"] = overlap(geometry, ref) if geometry is not None else 0.0
                if geometry is None:
                    assignment = "missed_dwelling"
                elif row[label + "_iou"] >= 0.50:
                    assignment = "matched_dwelling_at_50"
                elif row[label + "_iou"] == 0.0:
                    assignment = "disjoint_from_dwelling"
                else:
                    assignment = "partial_overlap_below_50"
                row[label + "_assignment"] = assignment
                if "pixel_axes_m" in case:
                    row[label + "_boundary"] = boundary_agreement(
                        geometry, ref, case["pixel_axes_m"]
                    )
        rows.append(row)
    paired = [r for r in rows if r["status"] == "confirmed_main_roof"]
    evaluations = {}
    for label in ("earlier", "matcher"):
        counts = Counter(r[label + "_assignment"] for r in rows if label + "_assignment" in r)
        total = counts.total()
        negatives = counts["assigned_on_no_dwelling"] + counts["correctly_withheld"]
        evaluations[label] = {
            "counts": dict(counts),
            "adjudicated": total,
            "confirmed_no_dwelling": negatives,
            "correct_or_withheld_at_50": (
                counts["matched_dwelling_at_50"] + counts["correctly_withheld"]
            )
            / total
            if total
            else None,
            "false_assignment_rate_on_no_dwelling": counts["assigned_on_no_dwelling"] / negatives
            if negatives
            else None,
        }
    result = {
        "ledger_sha256": fw.sha_file(path),
        "cursor": pulled["cursor"],
        "states": dict(Counter(r["status"] for r in rows)),
        "confirmed_main_roofs": len(paired),
        "mean_iou": {
            label: sum(r[label + "_iou"] for r in paired) / len(paired) if paired else None
            for label in ("earlier", "matcher")
        },
        "assignment_evaluation": evaluations,
        "scope": "Eave overlap uses confirmed main roofs, with missing predictions scored zero. Assignment also counts approved, explicit no-dwelling outcomes. Partial and disjoint outlines have separate counts. Unresolved sites are excluded.",
        "items": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    make = actions.add_parser("freeze")
    for flag in ("queue", "machine", "out"):
        make.add_argument("--" + flag, type=Path, required=True)
    review = actions.add_parser("score")
    for flag in ("ledger", "pull", "out"):
        review.add_argument("--" + flag, type=Path, required=True)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.queue, args.machine, args.out)
    else:
        print(score(args.ledger, args.pull, args.out)["states"])

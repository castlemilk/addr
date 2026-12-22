"""Compare roof-covered areas at named premises against prior human Fieldwork lot and unit decisions."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from shapely.geometry import shape
from shapely.ops import unary_union

from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_register import BASE
from scripts.ml.mooroolbark_support import overlap
from scripts.ml.scene_confidence import geographic


def read(path):
    return json.loads(path.read_bytes())


def parcel_key(unit):
    return tuple(str(unit[k]) for k in ("pfi", "plan", "lot"))


def reference_parts(decision, receipt, root):
    doc = receipt["document"]
    meta = doc["metadata"]["addr"]
    sid = meta["sceneId"]
    if (
        doc["id"] != decision["itemId"]
        or receipt["itemId"] != doc["id"]
        or receipt["origin"] != fw.DEFAULT_REMOTE_URL
        or receipt["projectId"] != fw.DEFAULT_PROJECT
        or receipt["revision"] >= decision["fieldwork"]["humanRevision"]
        or meta["proposalId"] != decision["proposalId"]
        or meta["proposedRingSha"] != decision["proposedRingSha"]
        or sid != decision["sceneId"]
    ):
        raise ValueError(f"Fieldwork reference no longer binds to {doc['id']}")
    scene_dir = root / "data/scenes" / sid
    frozen = scene_dir / "models" / (meta["base"]["modelSignature"] + ".json")
    scene = read(frozen if frozen.exists() else scene_dir / "latest.json")
    if (scene["image_sha256"], scene["model_signature"]) != (
        meta["base"]["imageSha256"],
        meta["base"]["modelSignature"],
    ):
        raise ValueError(f"Source changed for {doc['id']}")
    crop = meta["crop"]
    proposed = [a for a in doc["annotations"] if a["id"].startswith("new-")]
    if len(proposed) != 1:
        raise ValueError(f"Missing reviewed target in {doc['id']}")
    if decision["family"] == "split":
        units = meta["units"]
        by_mark = {"unit-" + u["id"]: u for u in units}
        marks = [(a, by_mark[a["id"]]) for a in doc["annotations"] if a["id"] in by_mark]
        remaining = [u for u in units if u not in [v for _, v in marks]]
        if len(remaining) != 1:
            raise ValueError(f"Unbound units in {doc['id']}")
        marks.append((proposed[0], remaining[0]))
    else:
        marks = [(proposed[0], meta.get("unitOf") or meta["lot"])]
    for a, unit in marks:
        rings = (
            decision.get("editedRingFrame")
            if a is proposed[0] and decision["word"] == "edited"
            else None
        )
        if a is proposed[0] and decision["word"] == "edited" and not rings:
            raise ValueError(f"Missing edited reference geometry for {doc['id']}")
        if not rings:
            rings = [
                [[crop["x0"] + x * crop["width"], crop["y0"] + y * crop["height"]] for x, y in ring]
                for ring in a["geometry"]["coordinates"]
            ]
        yield parcel_key(unit), geographic({"ring": rings[0], "holes": rings[1:]}, scene)


def prediction(db, pfi, *, paired):
    """Use all available property-specific evidence without seeing the reference roof."""
    c = db.execute("SELECT * FROM coverage WHERE pfi=?", (pfi,)).fetchone()

    def geometries(sql, args):
        return [shape(json.loads(r[0])) for r in db.execute(sql, args)]

    if paired:
        parts = geometries(
            """SELECT m.geometry FROM premise_member m JOIN premise_roof g ON g.id=m.roof
                              WHERE m.pfi=? AND NOT g.review_only""",
            (pfi,),
        )
        if parts:
            return unary_union(parts)
    surface = c["surface"]
    part = geometries(
        "SELECT geometry FROM roof_cover WHERE surface=? AND NOT review_only", (surface,)
    )
    if part:
        return part[0]
    lot = geometries("SELECT geometry FROM surface WHERE id=?", (surface,))[0]
    mapped = geometries(
        """SELECT f.geometry FROM shared_roof s JOIN footprint f ON s.mapped=f.id
                             WHERE s.surface=?""",
        (surface,),
    )
    observed = geometries(
        """SELECT a.geometry FROM shared_roof s JOIN aerial a ON s.aerial=a.id
                             WHERE s.surface=? AND a.complete AND a.score>=.65""",
        (surface,),
    )
    if mapped or observed:
        a, b = unary_union(mapped), unary_union(observed)
        g = a.intersection(b) if mapped and observed else unary_union([a, b])
        return lot.intersection(g)
    if c["address_result"] in ("both_sources", "aerial_only"):
        return lot.intersection(
            geometries("SELECT geometry FROM aerial WHERE id=?", (c["aerial_id"],))[0]
        )
    if c["address_result"] == "mapped_only":
        return lot.intersection(
            geometries("SELECT geometry FROM footprint WHERE id=?", (c["mapped_id"],))[0]
        )
    return None


def compare(root, before, after, decisions, official_source):
    pull = read(decisions)
    if pull["projectId"] != fw.DEFAULT_PROJECT or pull["origin"] != fw.DEFAULT_REMOTE_URL:
        raise ValueError("Expected a human decision export from the Mooroolbark review queue")
    receipts = root / fw._default_dir(pull["projectId"]) / "review/items"
    references, skipped = [], Counter()
    for d in sorted(
        pull["decisions"], key=lambda row: (row["family"] not in {"split", "unit"}, row["itemId"])
    ):
        if d["family"] not in {"lot", "unit", "split"}:
            continue
        if (
            d["fieldwork"]["source"] != "human:fieldwork"
            or d["fieldwork"].get("actor") not in fw.SHARED_ACTORS
            or d.get("conflict")
            or d.get("exceptions")
            or d["word"] not in {"right", "edited"}
        ):
            skipped["no accepted or corrected portion"] += 1
            continue
        for key, g in reference_parts(d, read(receipts / (d["itemId"] + ".json")), root):
            references.append((d, key, g))
    wanted = {key for _, key, _ in references}
    parcels = {}
    for f in sorted((root / "data/scene-parcels").glob("*.json")):
        for feat in read(f)["data"]["features"]:
            props = feat["properties"]
            if not all(k in props for k in ("pfi", "plan", "lot")):
                continue
            key = parcel_key(props)
            if key in wanted:
                g = shape(feat["geometry"])
                if key in parcels and not g.equals(parcels[key]):
                    raise ValueError(f"Conflicting registered parcel shapes for {key}")
                parcels[key] = g
    publication = read(official_source)
    linked_properties = defaultdict(set)
    for record in publication["links"]:
        linked_properties[record["parcel_pfi"]].add("VIC:" + record["property_pfi"])
    sites = defaultdict(list)
    for r in before.execute("""SELECT c.pfi,c.government_property,c.title,c.zone_context,s.geometry FROM coverage c
            JOIN surface s ON s.id=c.surface WHERE c.active AND c.numbered ORDER BY c.pfi"""):
        sites[r["government_property"]].append(
            (r["pfi"], r["title"], r["zone_context"], shape(json.loads(r["geometry"])))
        )
    reserved = {}
    for d, key, g in references:
        parcel = parcels.get(key)
        if parcel is None:
            skipped["missing cadastral parcel"] += 1
            continue
        # Crosswalk the named legal parcel, independently of the reference shape and either prediction.
        options = [site for pid in linked_properties[key[0]] for site in sites[pid]]
        candidates = sorted(
            ((overlap(parcel, s[-1]), s) for s in options), key=lambda c: (-c[0], c[1][0])
        )
        if not candidates or (
            len(candidates) > 1 and (candidates[0][0] < 0.85 or candidates[1][0] >= 0.8)
        ):
            skipped["no unique official parcel-to-address link"] += 1
            continue
        pfi, title, zone, _ = candidates[0][1]
        # The same human-approved portion can recur across queue families and captures.
        if any(overlap(g, old["ref"]) >= 0.85 for old in reserved.get(pfi, [])):
            skipped["repeat of same address and outline"] += 1
            continue
        row = {
            "pfi": int(pfi),
            "address": title,
            "zone": zone,
            "family": d["family"],
            "item": d["itemId"],
            "decision_revision": d["fieldwork"]["humanRevision"],
            "parcel": key,
            "parcel_iou": round(candidates[0][0], 4),
            "proposal_batch": bool(
                after.execute("SELECT cover_proposal FROM coverage WHERE pfi=?", (pfi,)).fetchone()[
                    0
                ]
            ),
            "ref": g,
        }
        for label, db, paired in (("before", before, False), ("after", after, True)):
            predicted = prediction(db, pfi, paired=paired)
            iou = (
                overlap(g, predicted) if predicted is not None and not predicted.is_empty else None
            )
            row[label] = {
                "outcome": "unresolved" if iou is None else "match" if iou >= 0.5 else "different",
                "iou": None if iou is None else round(iou, 4),
            }
        reserved.setdefault(pfi, []).append(row)
    rows = [
        {k: v for k, v in row.items() if k != "ref"}
        for by_site in reserved.values()
        for row in by_site
    ]

    def summarize(items):
        return {
            "references": len(items),
            "addresses": len({r["pfi"] for r in items}),
            **{
                label: dict(Counter(r[label]["outcome"] for r in items))
                for label in ("before", "after")
            },
        }

    return {
        "human_cursor": pull["cursor"],
        "decisions_sha256": fw.sha_file(decisions),
        "parcel_source_sha256": fw.sha_file(official_source),
        "skipped": dict(skipped),
        "all": summarize(rows),
        "split_or_unit": summarize([r for r in rows if r["family"] in {"split", "unit"}]),
        "commercial": summarize([r for r in rows if r["zone"] == "commercial"]),
        "proposal_batch": summarize([r for r in rows if r["proposal_batch"]]),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, default=BASE / "current.sqlite")
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--official-source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with (
        closing(sqlite3.connect(f"file:{args.before}?mode=ro", uri=True)) as b,
        closing(sqlite3.connect(f"file:{args.after}?mode=ro", uri=True)) as a,
    ):
        b.row_factory = a.row_factory = sqlite3.Row
        report = compare(Path("."), b, a, args.decisions, args.official_source)
        fw.write_json(args.out, report)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))

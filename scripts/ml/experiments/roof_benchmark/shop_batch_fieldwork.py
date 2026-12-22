"""Snapshot, plan, publish and verify a batch produced by shop_batch. Live writes use Fieldwork's proposal workflow."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shapely.affinity import affine_transform
from shapely.geometry import shape

from scripts.ml import fieldwork_review as fw
from scripts.ml.commercial_outline_corrections import client, get, to_geo
from scripts.ml.experiments.roof_benchmark.review_learning import (
    matches_published_roof_intersection,
    original_crop,
)
from scripts.ml.experiments.roof_benchmark.shop_batch import read
from scripts.ml.experiments.roof_benchmark.stair_access import local_metres


def fetch(api, item_id):
    return get(api, "GetItem", {"id": item_id})["item"]


def human_state(doc):
    return {k: v for k, v in doc.items() if k not in ("revision", "updatedAt", "agentReviews")}


def shop_number(label):
    """Fieldwork keeps the Vicmap designation, while the indoor map stores the bare unit number."""
    kind, _, number = label.strip().upper().partition(" ")
    return number.strip() if kind in ("UNIT", "SHOP") and number.strip() else label.strip().upper()


def site_items(api, project, roof_id):
    docs = fw._list_all(api, "ListItems", {"projectId": project, "tag": "commercial-roof"}, "items")
    rows = [d for d in docs if d["metadata"]["addr"].get("physicalItemId") == roof_id]
    by_id = {d["id"]: d for d in rows}
    unit = {key: shop_number(d["metadata"]["addr"]["unit"]) for key, d in by_id.items()}
    superseded = set()
    for key, doc in by_id.items():
        meta = doc["metadata"]["addr"]
        parent = meta.get("parentItemId")
        if parent in by_id:
            if (
                unit[parent] != unit[key]
                or by_id[parent]["metadata"]["addr"]["pfi"] != meta["pfi"]
                or parent in superseded
            ):
                raise ValueError("Conflicting roof proposal history for unit " + unit[key])
            superseded.add(parent)
    tips = [key for key in by_id if key not in superseded]
    shops = {unit[key]: by_id[key] for key in tips}
    if len(shops) != len(tips) or set(shops) != set(unit.values()):
        raise ValueError("Cannot identify a single current roof portion for each unit")
    visited = set()
    for key in tips:
        while key in by_id and key not in visited:
            visited.add(key)
            key = by_id[key]["metadata"]["addr"].get("parentItemId")
    if visited != set(by_id):
        raise ValueError("Unreachable roof proposals in this building")
    return shops


def snapshot(spec, folder, start_cursor):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "before.json"
    if dest.exists():
        raise ValueError("This batch already has a frozen baseline")
    api = client()
    project = fw.DEFAULT_PROJECT
    roof = fetch(api, spec["physicalRoofItemId"])
    shops = site_items(api, project, roof["id"])
    existing = fw._list_all(
        api, "ListItems", {"projectId": project, "tag": "estimated-shop-footprint"}, "items"
    )
    estimates = {
        d["metadata"]["addr"]["unit"]: d
        for d in existing
        if d["metadata"]["addr"].get("physicalRoofItemId") == roof["id"]
    }
    covered = set(estimates)
    for unit, proof in spec.get("legacyEstimateReviews", {}).items():
        if not any(r.get("id") == proof for r in shops[unit].get("agentReviews", [])):
            raise ValueError("Cannot verify earlier assessment for unit " + unit)
        covered.add(unit)
    current = start_cursor or ""
    while True:
        event = get(api, "ListChanges", {"projectId": project, "cursor": current, "limit": 500})
        current = event.get("nextCursor") or current
        if not event.get("hasMore"):
            break
    if covered.intersection(spec["cases"]):
        raise ValueError(
            "A selected shop already has an estimated footprint; review the existing item"
        )
    originals = folder / "originals"
    originals.mkdir(exist_ok=True)
    for unit in spec["cases"]:
        doc = shops[unit]
        if not matches_published_roof_intersection(doc, roof):
            raise ValueError("Source roof changed for unit " + unit)
        (originals / (unit + ".png")).write_bytes(original_crop(doc, Path("data/scenes")))
    fw.write_json(
        dest,
        {
            "origin": fw.DEFAULT_REMOTE_URL,
            "project": project,
            "cursor": current,
            "at": fw.now_iso(),
            "roof": roof,
            "shops": shops,
            "occupancyDocuments": estimates,
            "priorEstimateUnits": sorted(covered),
            "selectedUnits": list(spec["cases"]),
        },
    )


def save_assessment(api, base, mark, note):
    current = fetch(api, base["id"])
    if not fw._same(human_state(base), human_state(current)):
        raise ValueError("Reviewer changed the source document for " + base["id"])

    def latest(doc):
        return next(
            (
                r
                for r in reversed(doc.get("agentReviews") or [])
                if r.get("reviewer") == "codex" and r.get("annotationId") == mark
            ),
            {},
        )

    prior = latest(current)
    subject = fw.agent_review_subject(current, mark)
    if prior.get("notes") != note:
        if prior.get("id") != latest(base).get("id"):
            raise ValueError("Another assessment was saved on the same subject; reconcile it first")
        get(
            api,
            "SaveAgentReview",
            {
                "itemId": base["id"],
                "annotationId": mark,
                "expectedRevision": current["revision"],
                "reviewer": "codex",
                "decision": "uncertain",
                "notes": note,
            },
        )
    after = fetch(api, base["id"])
    result = latest(after)
    if not (
        fw._same(human_state(base), human_state(after))
        and result["notes"] == note
        and result["decision"] == "uncertain"
        and fw._same(subject, result["subject"])
        and result["humanApproval"] is False
        and result["trainingEligible"] is False
    ):
        raise ValueError("Assessment readback differs for " + base["id"])
    return {
        "itemId": base["id"],
        "annotationId": mark,
        "reviewId": result["id"],
        "revision": after["revision"],
    }


def publish(spec, folder, dry):
    baseline, stage, links = [
        read(folder / name) for name in ("before.json", "stage.json", "review-links.json")
    ]
    if baseline["origin"] != fw.DEFAULT_REMOTE_URL or baseline["project"] != fw.DEFAULT_PROJECT:
        raise ValueError("Unexpected Fieldwork destination")
    keys = {r["itemId"] for r in links.values()} | {spec["mapItemId"]}
    api = client(writing=not dry)
    if set(links) != set(baseline["selectedUnits"]) or not fw._same(
        human_state(fetch(api, baseline["roof"]["id"])), human_state(baseline["roof"])
    ):
        raise ValueError("Frozen cohort or shared roof changed")
    notes = {}
    for unit, link in links.items():
        base = baseline["shops"][unit]
        if base["id"] != link["parentItemId"]:
            raise ValueError("Unexpected parent for " + unit)
        notes[unit] = (base, link["parentAnnotationId"], link["note"])
    follow = spec.get("priorEstimateFollowUp")
    if follow:
        base = baseline["occupancyDocuments"][follow["unit"]]
        if base["id"] != follow["itemId"]:
            raise ValueError("Wrong existing shop footprint for follow-up")
        (mark,) = base["metadata"]["addr"]["targetIds"]
        href = (
            baseline["origin"] + "/?project=" + baseline["project"] + "&item=" + spec["mapItemId"]
        )
        notes["follow-up-" + follow["unit"]] = (
            base,
            mark,
            follow["note"] + "\n\nNeighbouring footprints and entrances\n" + href,
        )
    indexed = list(notes.values())
    with ThreadPoolExecutor(max_workers=4) as readers:
        checks = list(readers.map(lambda row: fetch(api, row[0]["id"]), indexed))
    if any(
        not fw._same(human_state(row[0]), human_state(current))
        for row, current in zip(indexed, checks, strict=True)
    ):
        raise ValueError("One or more source records have changed since this snapshot")
    if not dry:
        plan = read(folder / "publication-plan.json")
        if plan["stageSha"] != stage["stageSha"] or plan["conflicts"] or set(plan["items"]) != keys:
            raise ValueError("Create plan differs from the batch being published")
    result = fw.push(
        stage_dir=stage["stage"], url=baseline["origin"], project=baseline["project"], dry_run=dry
    )
    fw.write_json(folder / ("publication-plan.json" if dry else "publication.json"), result)
    allowed = ("create", "created", "skip_receipt", "skip_identical")
    if (
        result["conflicts"]
        or set(result["items"]) != keys
        or any(s not in allowed for s in result["items"].values())
    ):
        raise ValueError("A proposal conflicted with an existing item")
    print(result["items"], flush=True)
    if not dry:
        records = {}
        for unit, (base, mark, note) in notes.items():
            records[unit] = save_assessment(api, base, mark, note)
            fw.write_json(folder / "assessments.json", records)


def verify(spec, folder):
    baseline = read(folder / "before.json")
    records = read(folder / "assessments.json")
    packet = read(folder / "footprints.geojson")
    links = read(folder / "review-links.json")
    api = client()
    if not fw._same(baseline["roof"], fetch(api, baseline["roof"]["id"])):
        raise ValueError("Shared roof changed; resolve any new review before comparing cohorts")
    parents = site_items(api, baseline["project"], baseline["roof"]["id"])
    if set(parents) != set(baseline["shops"]):
        raise ValueError("Roof-to-address inventory changed")
    for unit, doc in parents.items():
        prior = baseline["shops"][unit]
        same = (
            fw._same(human_state(doc), human_state(prior))
            if unit in links
            else fw._same(doc, prior)
        )
        if not same:
            raise ValueError(
                "Unexpected change to roof geometry, human status or a control at unit " + unit
            )
    pull = fw.pull(out=folder / "pull", client=api)
    print("Read Fieldwork changes through", pull["cursor"], flush=True)
    agents = {r["id"]: r for r in read(pull["files"]["agents"])["reviews"]}
    for rec in records.values():
        rev = agents[rec["reviewId"]]
        if not (
            rev["provenanceVerified"]
            and rev["current"]
            and rev["actor"] == "agent:fieldwork:codex"
            and rev["humanApproval"] is False
            and rev["trainingEligible"] is False
        ):
            raise ValueError("Unverified assessment " + rec["reviewId"])
    occupancy = read(pull["files"]["occupancy"])
    estimates = {r["itemId"]: r for r in occupancy["estimates"]}
    (maprow,) = [r for r in occupancy["entranceMaps"] if r["itemId"] == spec["mapItemId"]]
    if maprow["fieldwork"]["humanRevision"] or maprow["document"]["status"] != "unreviewed":
        raise ValueError(
            "A human reviewed the entrance map during publication; preserve and reconcile it"
        )
    geoms = {f["id"]: f for f in packet["features"]}
    marks = maprow["document"]["annotations"]
    expected = {
        k
        for k, f in geoms.items()
        if f["properties"]["kind"]
        in ("estimated-enclosure", "door-search-wall", "boundary-recheck")
    }
    if {m["id"] for m in marks} != expected or not all(
        fw._same(m["geometry"], geoms[m["id"]]["geometry"]) for m in marks
    ):
        raise ValueError("Map does not reproduce the footprints and wall intervals")
    corr = {r["itemId"] for r in links.values()} | {maprow["itemId"]}
    raw = read(pull["files"]["decisions"])["decisions"]
    roofs = read(pull["files"]["commercial"])
    if any(r["itemId"] in corr for r in raw + roofs["items"] + roofs["physicalRoofItems"]):
        raise ValueError("A draft was incorrectly counted as a human decision or a roof")
    quality = {}
    scenes = fw.Scenes(Path("."))
    for u, link in links.items():
        row = estimates[link["itemId"]]
        doc = row["document"]
        meta = doc["metadata"]["addr"]
        if (
            row["fieldwork"]["humanRevision"]
            or doc["status"] != "unreviewed"
            or meta["trainingEligible"] is not False
            or meta["roofPortionItemId"] != parents[u]["id"]
        ):
            raise ValueError("Unexpected shop review state for " + u)
        (ann,) = doc["annotations"]
        if not fw._same(ann, row["originalEstimate"]) or ann["properties"]["addr"].get(
            "geometry_reviewed"
        ):
            raise ValueError("Geometry changed for " + u)
        c = meta["crop"]
        src = doc["source"]
        data, frame = [api.request("GET", src[role]["url"]) for role in ("image", "model")]
        if not (
            data[0] == frame[0] == 200
            and fw.sha256(data[2]) == src["imageSha256"] == parents[u]["source"]["imageSha256"]
            and fw.sha256(frame[2]) == src["model"]["sha256"]
            and data[2] == (folder / "originals" / (u + ".png")).read_bytes()
        ):
            raise ValueError("Source image or model bytes failed verification for " + u)
        obj = geoms["unit-" + u + "-estimate"]
        if meta["workingEstimateSha256"] != fw.sha256(fw.canonical(obj)):
            raise ValueError("Source evidence changed for " + u)
        native = affine_transform(
            shape(ann["geometry"]), [c["width"], 0, 0, c["height"], c["x0"], c["y0"]]
        )
        published = to_geo(native, scenes.verify_image(meta["sceneId"])["model"])
        ref = shape(obj["geometry"])
        metric = local_metres(ref.centroid.coords[0])
        delta = metric(published).symmetric_difference(metric(ref)).area
        if delta > 0.0001:
            raise ValueError("Hosted footprint differs from the estimate for " + u)
        quality[u] = {
            "itemId": doc["id"],
            "publishedRevision": doc["revision"],
            "roofSourceId": parents[u]["id"],
            "roundTripDifferenceM2": delta,
            "humanStatus": doc["status"],
            "grossAreaM2": obj["properties"]["grossAreaM2"],
        }
    actual = {
        r["document"]["metadata"]["addr"]["unit"]
        for r in estimates.values()
        if r["document"]["metadata"]["addr"].get("physicalRoofItemId") == baseline["roof"]["id"]
    }
    if actual != set(baseline["occupancyDocuments"]) | set(links):
        raise ValueError("The active enclosure inventory changed outside the batch")
    follow = spec.get("priorEstimateFollowUp")
    if follow:
        old = baseline["occupancyDocuments"][follow["unit"]]
        current = estimates[follow["itemId"]]["document"]
        if not fw._same(human_state(old), human_state(current)):
            raise ValueError("Existing enclosure or human status changed during recheck")
    final = sorted(set(baseline["priorEstimateUnits"]) | actual)
    result = {
        "origin": baseline["origin"],
        "fromCursor": baseline["cursor"],
        "toCursor": pull["cursor"],
        "at": fw.now_iso(),
        "beforeEstimateUnits": baseline["priorEstimateUnits"],
        "afterEstimateUnits": final,
        "registeredUnits": len(parents),
        "newEstimates": quality,
        "entranceMapId": maprow["itemId"],
        "mapMarkCount": len(marks),
        "assessments": records,
        "unreviewedNewEstimates": len(quality),
        "newHumanLabels": 0,
        "caseScores": read(folder / "scores.json"),
    }
    fw.write_json(folder / "verified.json", result)
    print(
        "Verified",
        len(quality),
        "estimates,",
        len(marks),
        "map marks and",
        len(records),
        "linked agent assessments.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "plan", "publish", "verify"))
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--since", default="", help="Starting Fieldwork cursor for a fresh snapshot"
    )
    opts = parser.parse_args()
    spec = read(opts.evidence)
    if opts.action == "snapshot":
        snapshot(spec, opts.run, opts.since)
    elif opts.action == "verify":
        verify(spec, opts.run)
    else:
        publish(spec, opts.run, opts.action == "plan")

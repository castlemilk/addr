"""Stage, publish and verify immutable successors to source-bound commercial Fieldwork proposals."""

import argparse
import base64
import io
import json
import math
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union

from . import fieldwork_review as fw
from .mooroolbark_fieldwork import overlays, pixel_parts
from .mooroolbark_register import BASE
from .scene_confidence import geographic
from .training.common import pixel_size_m

TAG = "mooroolbark-commercial-corrections"
ROOT = Path(".")
LABELS = [r for r in fw.LABELS if r["suffix"] in {"current", "proposed", "unit", "lot"}]


def read(path):
    return json.loads(Path(path).read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def client(writing=False):
    return fw.Client(fw.DEFAULT_REMOTE_URL, fw.guard_origin(fw.DEFAULT_REMOTE_URL, not writing))


def get(api, method, data):
    code, result = api.rpc(method, data)
    if code != 200:
        raise fw.ReviewError(f"{method} returned {code} for {data.get('id', '')}")
    return result


def decision(item, reviewer):
    return next(
        (
            review
            for review in reversed(item.get("agentReviews", []))
            if review["reviewer"] == reviewer and not review.get("annotationId")
        ),
        None,
    )


def successors(api):
    indexed = {}
    for child in fw._list_all(
        api, "ListItems", {"projectId": fw.DEFAULT_PROJECT, "tag": TAG}, "items"
    ):
        meta = child.get("metadata", {}).get("addr", {})
        if meta.get("family") == fw.COMMERCIAL_FAMILY and meta.get("parentItemId"):
            indexed.setdefault(meta["parentItemId"], set()).add(child["id"])
    return indexed


def pending_flags(items, reviewer, children):
    selected = []
    for item in items:
        review = decision(item, reviewer)
        if (
            item["id"] not in children
            and item["status"] == "unreviewed"
            and item.get("metadata", {}).get("addr", {}).get("family") == fw.COMMERCIAL_FAMILY
            and review
            and review["decision"] == "needs_adjustment"
            and fw._same(review["subject"], fw.agent_review_subject(item))
        ):
            selected.append(item)
    return selected


def snapshot(folder, tag, reviewer):
    api = client()
    items = fw._list_all(api, "ListItems", {"projectId": fw.DEFAULT_PROJECT, "tag": tag}, "items")
    selected = pending_flags(items, reviewer, successors(api))
    dest = folder / "parent-items.json"
    require(not dest.exists(), "Use a new directory to preserve the previous snapshot")
    fw.write_json(
        dest, {"project": fw.DEFAULT_PROJECT, "origin": fw.DEFAULT_REMOTE_URL, "items": selected}
    )
    return {"snapshot": str(dest), "pending": len(selected)}


def to_geo(geometry, model):
    parts = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    return unary_union(
        [
            geographic(
                {"ring": list(p.exterior.coords), "holes": [list(h.coords) for h in p.interiors]},
                model,
            )
            for p in parts
        ]
    )


def parent_subject(item):
    return fw.agent_review_subject(item)


def source_review(item, spec):
    meta = item["metadata"]["addr"]
    reviews = [r for r in item.get("agentReviews", []) if r["id"] == spec["assessmentId"]]
    require(len(reviews) == 1, "Flagging assessment is missing")
    review = reviews[0]
    require(
        item["projectId"] == fw.DEFAULT_PROJECT
        and item["adapter"] == "addr-scene"
        and meta["family"] == fw.COMMERCIAL_FAMILY
        and meta["trainingEligible"] is False
        and item["status"] == "unreviewed"
        and item["revision"] == spec["parentRevision"]
        and meta["pfi"] == spec["pfi"],
        "Reconcile the current parent and human decision first",
    )
    require(
        review["source"] == "agent:fieldwork"
        and review["decision"] == "needs_adjustment"
        and review["humanApproval"] is False
        and review["trainingEligible"] is False
        and decision(item, review["reviewer"]) == review
        and fw._same(review["subject"], parent_subject(item)),
        "The flag no longer applies to the current image and annotations",
    )
    require(
        meta["base"]["imageSha256"] == spec["imageSha256"]
        and meta["base"]["modelSignature"] == spec["modelSignature"]
        and item["source"]["image"]["sha256"] == spec["cropSha256"],
        "Unbound source in trace",
    )
    return meta


def make_case(db, bundle, item, spec, batch_tag, finer=()):
    meta = source_review(item, spec)
    row = db.execute(
        """SELECT s.geometry land,c.title,c.government_property,c.unit,m.geometry member,
          i.image_sha,i.signature,a.scene FROM coverage c JOIN surface s ON s.id=c.surface
          JOIN premise_member m USING(pfi) JOIN premise_roof g ON g.id=m.roof JOIN aerial a ON a.id=g.aerial
          JOIN imagery i ON i.scene=a.scene WHERE c.pfi=? AND m.roof=? AND c.active AND c.numbered
          AND c.zone_context='commercial'""",
        (meta["pfi"], meta["roofGroup"]),
    ).fetchone()
    require(
        row
        and (row["government_property"], row["scene"], row["image_sha"], row["signature"])
        == (meta["propertyId"], meta["sceneId"], spec["imageSha256"], spec["modelSignature"]),
        "Property or source changed",
    )
    sd = bundle.scenes.verify_image(row["scene"])
    model = sd["model"]
    require(
        (model["model_signature"], model["image_sha256"]) == (row["signature"], row["image_sha"]),
        "Image generation changed",
    )
    c = meta["crop"]
    x, y, w, h = (c[k] for k in ("x0", "y0", "width", "height"))
    clip = box(x, y, x + w, y + h)
    marks = {a["id"]: a for a in item["annotations"]}
    targets = meta["targetIds"]
    require(
        len(set(targets)) == len(targets) and all(t in marks for t in targets) and targets,
        "Incomplete parent targets",
    )

    def pixels(mark):
        return affine_transform(shape(mark["geometry"]), [w, 0, 0, h, x, y])

    original = unary_union([pixels(marks[t]) for t in targets])
    ground = shape(json.loads(row["land"]))
    parcel_px = unary_union(pixel_parts(ground, model))
    require(
        ground.geom_type in ("Polygon", "MultiPolygon") and ground.is_valid and not ground.is_empty,
        "Invalid registered ground",
    )
    ring = spec.get("nativeRoofRing")
    retained = spec.get("retainTargetIds")
    require(
        bool(ring) != bool(retained), "Choose one trace or a specific list of original components"
    )
    if retained:
        require(
            len(retained) == len(set(retained)) and set(retained) < set(targets),
            "Invalid component selection",
        )
        changed = unary_union([pixels(marks[t]) for t in retained])
    else:
        support = Polygon(ring, spec.get("nativeRoofHoles", []))
        require(
            support.is_valid and not support.is_empty and clip.covers(support),
            "Invalid or off-frame native trace",
        )
        changed = parcel_px.intersection(support)
    require(
        changed.geom_type in ("Polygon", "MultiPolygon")
        and changed.is_valid
        and changed.area > 0
        and clip.buffer(1e-7).covers(changed)
        and parcel_px.buffer(1e-6).covers(changed),
        "Correction is invalid, empty, outside its crop or outside the registered property",
    )
    require(
        original.symmetric_difference(changed).area > 1e-5,
        "New proposal would duplicate its parent",
    )
    place = meta["pfi"]
    metric = pixel_size_m(model) ** 2
    require(
        spec["reason"].strip() and spec["uncertainty"].strip(),
        "Record the visible change and evidence limits",
    )
    props = {
        "address": row["title"],
        "property": meta["propertyId"],
        "group": meta["roofGroup"],
        "imageSha256": row["image_sha"],
        "modelSignature": row["signature"],
        "cropSha256": spec["cropSha256"],
        "originalGeometrySha256": fw.sha256(row["member"].encode()),
        "baselineProposalId": meta.get("baselineProposalId", meta["proposalId"]),
        "parentItemId": item["id"],
        "parentRevision": item["revision"],
        "assessmentId": spec["assessmentId"],
        "parentTargetHash": fw.sha256(fw.canonical([marks[t] for t in targets])),
        "beforeAreaM2": original.area * metric,
        "areaM2": changed.area * metric,
        "scope": meta["scope"],
        "reason": spec["reason"],
        "uncertainty": spec["uncertainty"],
        "humanApproval": False,
        "trainingEligible": False,
    }
    if finer:
        props["finerImagery"] = finer
    feature = {
        "type": "Feature",
        "id": place,
        "geometry": mapping(to_geo(changed, model)),
        "properties": props,
    }
    fingerprint = fw.sha256(fw.canonical(feature))
    identifier = f"commercial-correction-{place}-{fingerprint[:12]}"
    objects = []
    for mark in marks.values():
        suffix = mark["labelId"].removeprefix(fw.DEFAULT_PROJECT + "-")
        if mark["id"] in targets:
            suffix = "current"
            title = "Earlier roof portion from " + item["id"]
        elif suffix in ("unit", "lot"):
            title = "Registered property" if suffix == "lot" else "Neighbouring registered parcel"
        else:
            continue
        geom = pixels(mark)
        objects.extend(
            overlays([geom], clip, "before-" + mark["id"], suffix, title, "fieldwork-parent")
        )
    parts = [changed] if changed.geom_type == "Polygon" else list(changed.geoms)
    objects.extend(
        overlays(
            parts,
            clip,
            f"corrected-{place}",
            "proposed",
            "Revised roof-covered portion",
            "agent-proposal:source-pixel-review",
        )
    )
    next_meta = {
        "pfi": place,
        "unit": row["unit"],
        "propertyId": meta["propertyId"],
        "roofGroup": meta["roofGroup"],
        "scope": meta["scope"],
        "parentItemId": item["id"],
        "parentRevision": item["revision"],
        "parentAssessmentId": spec["assessmentId"],
        "parentTargetHash": props["parentTargetHash"],
        "baselineProposalId": props["baselineProposalId"],
        "proposalId": fingerprint,
        "targetIds": [o["id"] for o, label in objects if label == "proposed"],
        "areaM2": props["areaM2"],
        "previousAreaM2": props["beforeAreaM2"],
        "trainingEligible": False,
    }
    if finer:
        next_meta["finerImagery"] = finer
    note = (
        f"# Inspect the cyan correction on the original aerial. Grey marks the earlier proposal, red the registered lot and amber the adjoining lots. "
        f"{spec['reason']} {spec['uncertainty']}\n# Earlier Fieldwork item: {fw.DEFAULT_REMOTE_URL}/?project={fw.DEFAULT_PROJECT}&item={item['id']}"
    )
    if finer:
        note += (
            "\n# Finer image checks: "
            + ", ".join(f"{r['provider']} ({100 * r['gridM']:.1f} cm/pixel)" for r in finer)
            + ". The registered ground lot defines the maximum extent of this shop portion."
        )
    new = bundle._scene_item(
        identifier,
        "Roof correction · " + row["title"],
        fw.COMMERCIAL_FAMILY,
        next_meta,
        sd,
        objects,
        [],
        None,
        [TAG, batch_tag, "commercial-roof", "property-portion"],
        note,
        fixed_crop=(x, y, w, h),
    )
    fw.check_item(new, {bundle.label_id(label["suffix"]) for label in LABELS})
    require(
        new["source"]["image"]["sha256"] == item["source"]["image"]["sha256"],
        "The original crop was not reproduced",
    )
    rebuilt = unary_union(
        [pixels(a) for a in new["annotations"] if a["id"] in next_meta["targetIds"]]
    )
    require(
        rebuilt.symmetric_difference(changed).area < 1e-5,
        "The staged geometry differs from the inspected trace",
    )
    preceding = unary_union(
        [pixels(a) for a in new["annotations"] if a["labelId"] == bundle.label_id("current")]
    )
    require(
        preceding.symmetric_difference(original).area < 1e-5,
        "The earlier comparison omits original geometry",
    )
    return feature


def stage(folder):
    snapshot = read(folder / "parent-items.json")
    require(
        (snapshot["project"], snapshot["origin"]) == (fw.DEFAULT_PROJECT, fw.DEFAULT_REMOTE_URL),
        "Wrong source project",
    )
    parents = {i["id"]: i for i in snapshot["items"]}
    drafts = read(folder / "drafts.json")
    cases = drafts["cases"]
    require(
        cases
        and len({c["parentId"] for c in cases}) == len(cases) == len({c["pfi"] for c in cases}),
        "Expected unique case and address identifiers",
    )
    tag = drafts["batchTag"]
    require(
        re.fullmatch(r"mooroolbark-[a-z0-9-]+", tag) and tag != TAG,
        "Choose a distinct Mooroolbark batch tag",
    )
    bundle = fw.SceneBundle(ROOT, fw.DEFAULT_PROJECT, tag)
    fine_path = folder / "imagery-check.json"
    detail = {r["pfi"]: r for r in read(fine_path)} if fine_path.exists() else {}
    with closing(sqlite3.connect(f"file:{BASE / 'current.sqlite'}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        features = []
        for case in cases:
            item = parents[case["parentId"]]
            finer = []
            entry = detail.get(case["pfi"])
            for name, ref in entry["sources"].items() if entry else ():
                if detail_crop(folder, item, entry, name) is not None:
                    finer.append(
                        {
                            "provider": name,
                            "cropSha256": ref["sha256"],
                            "gridM": ref["grid_m"],
                            "alignmentResidualM": ref["alignment"]["local"]["holdout_residual_m"],
                            "tileListSha256": fw.sha256(fw.canonical(ref["tiles"])),
                        }
                    )
            features.append(make_case(db, bundle, item, case, tag, finer))
    proposal_path = folder / "corrections.geojson"
    fw.write_json(proposal_path, {"type": "FeatureCollection", "features": features})
    inputs = {
        key: {"sha256": fw.sha_file(folder / name)}
        for key, name in (
            ("parents", "parent-items.json"),
            ("drafts", "drafts.json"),
            ("corrections", "corrections.geojson"),
        )
    }
    if detail:
        inputs["finerImagery"] = {"sha256": fw.sha_file(fine_path)}
    return fw.write_bundle(bundle, inputs, folder / "stage", LABELS)


def detail_crop(folder, item, entry, provider):
    """Accept a finer view only when the local alignment, source frame and crop agree."""
    source = entry["sources"].get(provider, {})
    if (
        not source.get("accepted")
        or source.get("coverage", 0) < 1
        or not source.get("alignment", {}).get("local", {}).get("accepted")
    ):
        return None
    meta = item["metadata"]["addr"]
    c = meta["crop"]
    bounds = [c["x0"], c["y0"], c["x0"] + c["width"], c["y0"] + c["height"]]
    require(
        meta["base"]["imageSha256"] == entry["source"]
        and entry["pfi"] == meta["pfi"]
        and bounds == entry["crop"],
        "Fine image belongs to another source or crop",
    )
    fine_path = folder / source["file"]
    require(fw.sha_file(fine_path) == source["sha256"], "Fine image checksum differs")
    image = Image.open(fine_path).convert("RGB")
    k = source["alignment"]["k"]
    require(
        type(k) is int and k > 1 and source["grid_m"] > 0, "Expected a finer registered image grid"
    )
    require(image.size == (c["width"] * k, c["height"] * k), "Fine image shape differs")
    return image, k, source["grid_m"]


def preview(folder, stage_id, detail=None, provider="google20"):
    """Draw earlier and revised geometry from the actual staged documents, including every ring."""
    require(re.fullmatch(r"[a-f0-9]{12}", stage_id), "Invalid stage identifier")
    staged = folder / "stage" / stage_id
    manifest = read(staged / "manifest.json")
    detail_rows = {r["pfi"]: r for r in read(detail)} if detail else {}
    output = folder / "preview" / stage_id
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for iid in manifest["items"]:
        item = read(staged / "items" / (iid + ".json"))
        require(fw.request_sha(item) == manifest["requestSha256"][iid], "Preview document changed")
        meta = item["metadata"]["addr"]
        digest = item["source"]["image"]["sha256"]
        image_path = staged / "blobs" / digest
        require(fw.sha_file(image_path) == digest, "Preview crop changed")
        original = Image.open(image_path).convert("RGB")
        w, h = original.size
        groups = {
            label: [
                shape(mark["geometry"])
                for mark in item["annotations"]
                if mark["labelId"] == fw.DEFAULT_PROJECT + "-" + label
            ]
            for label in ("current", "proposed")
        }
        x0, y0, x1, y1 = unary_union(groups["current"] + groups["proposed"]).bounds
        bbox = [
            max(0, math.floor(x0 * w) - 7),
            max(0, math.floor(y0 * h) - 7),
            min(w, math.ceil(x1 * w) + 7),
            min(h, math.ceil(y1 * h) + 7),
        ]
        fine = (
            detail_crop(detail.parent, item, detail_rows[meta["pfi"]], provider)
            if detail and meta["pfi"] in detail_rows
            else None
        )
        panels = [
            ("Original photograph", original, 1, [], None),
            ("Earlier outline", original, 1, groups["current"], "#20c3ff"),
        ]
        if fine:
            ref, k, mpp = fine
            panels.append((f"Finer photograph · {100 * mpp:.1f} cm/pixel", ref, k, [], None))
        else:
            ref, k = original, 1
        panels.append(("Revised shop roof portion", ref, k, groups["proposed"], "#36f5b2"))
        pw, ph = 255, 243
        sheet = Image.new("RGB", (len(panels) * pw, ph + 70), "#f2f4ef")
        pen = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=17)
        small = ImageFont.load_default(size=14)
        pen.text(
            (8, 4),
            item["title"].split("·")[-1].strip().split(" MOOROOLBARK")[0],
            font=font,
            fill="#193735",
        )
        for j, (label, photo, k, outlines, color) in enumerate(panels):
            crop = photo.crop(tuple(k * v for v in bbox))
            ratio = min((pw - 8) / crop.width, (ph - 6) / crop.height)
            rw, rh = round(crop.width * ratio), round(crop.height * ratio)
            crop = crop.resize(
                (rw, rh), Image.Resampling.NEAREST if k == 1 else Image.Resampling.LANCZOS
            )
            draw = ImageDraw.Draw(crop)
            for g in outlines:
                for p in [g] if g.geom_type == "Polygon" else g.geoms:
                    for ring in [p.exterior, *p.interiors]:
                        coords = [
                            (
                                (x * w - bbox[0]) * rw / (bbox[2] - bbox[0]),
                                (y * h - bbox[1]) * rh / (bbox[3] - bbox[1]),
                            )
                            for x, y in ring.coords
                        ]
                        draw.line(coords, fill="#153331", width=3, joint="curve")
                        draw.line(coords, fill=color, width=1, joint="curve")
            sheet.paste(crop, (j * pw + (pw - rw) // 2, 50 + (ph - rh) // 2))
            pen.text((j * pw + 5, 30), label, font=small, fill="#193735")
        name = f"{meta['pfi']}.png"
        sheet.save(output / name)
        rows.append(
            {
                "pfi": meta["pfi"],
                "item": iid,
                "path": name,
                "sha256": fw.sha_file(output / name),
                "cropSha256": digest,
                "finerSource": provider if fine else None,
            }
        )
    fw.write_json(output / "index.json", {"stage": stage_id, "items": rows})
    return {"preview": str(output), "items": len(rows)}


def publish(folder, stage_id):
    require(re.fullmatch(r"[a-f0-9]{12}", stage_id), "Expected the inspected stage digest")
    staged = folder / "stage" / stage_id
    manifest = read(staged / "manifest.json")
    frozen = read(folder / "parent-items.json")
    parents = {it["id"]: it for it in frozen["items"]}
    specs = {s["parentId"]: s for s in read(folder / "drafts.json")["cases"]}
    require(
        manifest["stageSha"] == stage_id
        and manifest["projectId"] == fw.DEFAULT_PROJECT
        and manifest["set"] == read(folder / "drafts.json")["batchTag"],
        "Unexpected staged batch",
    )
    for key, name in (
        ("parents", "parent-items.json"),
        ("drafts", "drafts.json"),
        ("corrections", "corrections.geojson"),
    ):
        require(
            fw.sha_file(folder / name) == manifest["inputs"][key]["sha256"],
            "Drafts or scoring inputs changed since preview",
        )
    if "finerImagery" in manifest["inputs"]:
        require(
            fw.sha_file(folder / "imagery-check.json")
            == manifest["inputs"]["finerImagery"]["sha256"],
            "Finer-image evidence changed",
        )
    docs = [read(staged / "items" / (key + ".json")) for key in manifest["items"]]
    require(
        {d["metadata"]["addr"]["parentItemId"] for d in docs} == set(specs)
        and len(docs) == len(specs)
        and all(fw.request_sha(d) == manifest["requestSha256"][d["id"]] for d in docs),
        "Staged successor set changed",
    )
    api = client(writing=True)
    existing = successors(api)
    sources = {}
    for child in docs:
        pid = child["metadata"]["addr"]["parentItemId"]
        require(
            not (existing.get(pid, set()) - {child["id"]}),
            "Another correction exists for this parent. Review the successor first.",
        )
        live = get(api, "GetItem", {"id": pid})["item"]
        source_review(live, specs[pid])
        require(
            fw.same_document(live, parents[pid]),
            f"Parent {pid} changed; reconcile before publishing",
        )
        sources[pid] = live
    result = fw.push(stage_dir=staged, url=fw.DEFAULT_REMOTE_URL)
    require(
        result["status"] == "pushed" and not result["conflicts"],
        "Incomplete Fieldwork publication; rerun after reconciliation",
    )
    images = set()
    receipts = []
    for child in docs:
        item = get(api, "GetItem", {"id": child["id"]})["item"]
        m = item["metadata"]["addr"]
        # A later human edit should never be replaced. Keep the original create receipt for comparison.
        receipt = read(
            fw._default_dir(fw.DEFAULT_PROJECT) / "review/items" / (child["id"] + ".json")
        )
        require(
            fw.same_document(receipt["document"], child),
            "Fieldwork creation receipt differs from the frozen proposal",
        )
        if item["revision"] == receipt["revision"]:
            require(
                fw.same_document(item, child),
                "Fieldwork readback differs from the proposed geometry",
            )
        for sha in manifest["itemAssets"][child["id"]]:
            if sha not in images:
                code, _, data = api.request("GET", "/api/v1/assets/" + sha)
                require(
                    code == 200 and fw.sha256(data) == sha,
                    "Original crop or correction frame did not verify",
                )
                images.add(sha)
        pid = child["metadata"]["addr"]["parentItemId"]
        parent = get(api, "GetItem", {"id": pid})["item"]
        require(
            fw.same_document(parent, sources[pid]),
            "Parent changed during publication; inspect its current review",
        )
        receipts.append(
            {
                "pfi": m["pfi"],
                "parent": pid,
                "parentRevision": parent["revision"],
                "child": item["id"],
                "creationRevision": receipt["revision"],
                "currentRevision": item["revision"],
                "humanStatus": item["status"],
                "cropSha256": item["source"]["image"]["sha256"],
                "trainingEligible": m["trainingEligible"],
                "url": fw.DEFAULT_REMOTE_URL
                + "/?project="
                + fw.DEFAULT_PROJECT
                + "&item="
                + item["id"],
            }
        )
    fw.write_json(
        folder / "fieldwork-verification.json",
        {
            "stage": stage_id,
            "verifiedAt": fw.now_iso(),
            "items": receipts,
            "assetsVerified": len(images),
            "origin": fw.DEFAULT_REMOTE_URL,
            "project": fw.DEFAULT_PROJECT,
        },
    )
    return {"verified": len(receipts), "stage": stage_id}


def index_for_map(folder, stage_id):
    """Expose verified proposals and optional registered photo crops in the local address viewer."""
    release = read(folder / "fieldwork-verification.json")
    require(
        (release["stage"], release["project"], release["origin"])
        == (stage_id, fw.DEFAULT_PROJECT, fw.DEFAULT_REMOTE_URL),
        "Publish and read back this exact stage first",
    )
    staged = folder / "stage" / stage_id
    manifest = read(staged / "manifest.json")
    correction_file = folder / "corrections.geojson"
    require(
        fw.sha_file(correction_file) == manifest["inputs"]["corrections"]["sha256"],
        "Correction file changed",
    )
    features = {f["id"]: f for f in read(correction_file)["features"]}
    require(set(features) == {r["pfi"] for r in release["items"]}, "Missing Fieldwork receipts")
    detail = {}
    if "finerImagery" in manifest["inputs"]:
        path = folder / "imagery-check.json"
        require(
            fw.sha_file(path) == manifest["inputs"]["finerImagery"]["sha256"],
            "Detail report changed",
        )
        detail = {r["pfi"]: r for r in read(path)}
    directory = BASE / "commercial-corrections"
    directory.mkdir(parents=True, exist_ok=True)
    scenes = fw.Scenes(ROOT)
    with fw._lock(directory / "install.lock"):
        for record in release["items"]:
            pfi = record["pfi"]
            item = read(staged / "items" / (record["child"] + ".json"))
            feature = features[pfi]
            m = item["metadata"]["addr"]
            require(
                fw.request_sha(item) == manifest["requestSha256"][record["child"]]
                and fw.sha256(fw.canonical(feature)) == m["proposalId"]
                and m["pfi"] == pfi
                and record["creationRevision"] == record["currentRevision"]
                and record["humanStatus"] == "unreviewed"
                and record["trainingEligible"] is False,
                "Reconcile changed Fieldwork geometry or decisions before indexing",
            )
            c = m["crop"]
            model = scenes.verify_image(m["sceneId"])["model"]
            require(
                model["image_sha256"] == m["base"]["imageSha256"]
                and model["model_signature"] == m["base"]["modelSignature"],
                "Base source changed",
            )
            earlier = unary_union(
                [
                    affine_transform(
                        shape(mark["geometry"]), [c["width"], 0, 0, c["height"], c["x0"], c["y0"]]
                    )
                    for mark in item["annotations"]
                    if mark["labelId"] == fw.DEFAULT_PROJECT + "-current"
                ]
            )
            row = {
                "project": release["project"],
                "origin": release["origin"],
                "verifiedAt": release["verifiedAt"],
                "item": item["id"],
                "parent": m["parentItemId"],
                "scene": m["sceneId"],
                "feature": feature,
                "earlierGeometry": mapping(to_geo(earlier, model)),
            }
            if pfi in detail:
                fine = detail_crop(folder, item, detail[pfi], "google20")
                if fine:
                    img, _, grid = fine
                    data = io.BytesIO()
                    img.save(data, format="WEBP", lossless=True)
                    row["photo"] = {
                        "label": f"Google aerial · {100 * grid:.1f} cm/pixel",
                        "x": m["crop"]["x0"],
                        "y": m["crop"]["y0"],
                        "w": m["crop"]["width"],
                        "h": m["crop"]["height"],
                        "data": "data:image/webp;base64,"
                        + base64.b64encode(data.getvalue()).decode("ascii"),
                    }
            target = directory / f"{pfi}.json"
            if target.exists():
                current = read(target)
                require(
                    current["item"] in (row["item"], row["parent"]),
                    "Another successor is already indexed",
                )
            with tempfile.NamedTemporaryFile(mode="wb", dir=directory, delete=False) as tmp:
                tmp.write(fw.canonical(row))
            os.replace(tmp.name, target)
    return {"indexed": len(features), "path": str(directory)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("snapshot", "stage", "preview", "publish", "map"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        if name == "snapshot":
            cmd.add_argument("--tag", required=True)
            cmd.add_argument("--reviewer", default="codex")
        if name in ("preview", "publish", "map"):
            cmd.add_argument("--stage", required=True)
        if name == "preview":
            cmd.add_argument("--detail", type=Path)
            cmd.add_argument("--provider", default="google20")
    args = parser.parse_args()
    if args.command == "snapshot":
        print(json.dumps(snapshot(args.run, args.tag, args.reviewer)))
    elif args.command == "stage":
        print(json.dumps(stage(args.run)))
    elif args.command == "preview":
        print(json.dumps(preview(args.run, args.stage, args.detail, args.provider)))
    elif args.command == "map":
        print(json.dumps(index_for_map(args.run, args.stage)))
    else:
        print(json.dumps(publish(args.run, args.stage)))

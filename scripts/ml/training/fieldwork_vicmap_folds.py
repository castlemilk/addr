"""Publish source-bound, editable Vicmap fold proposals and read their native geometry back."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import mooroolbark_vicmap_corpus as corpus

OUT = Path("docs/mooroolbark-residential/vicmap-fold-pair")
WORK = Path(".run/vicmap-fold-pair")
PARENT_RUN = Path("data/training/roof-surfaces/runs/682c586ac0eba607")
SET = "mooroolbark-vicmap-fold-pair"


def source_rows():
    manifest = json.loads((PARENT_RUN / "manifest.json").read_bytes())
    if (
        corpus.digest((PARENT_RUN / "corpus.jsonl").read_bytes())
        != manifest["files"]["corpus.jsonl"]
    ):
        raise ValueError("Source corpus changed")
    return {
        r["pfi"]: r
        for r in corpus.records(PARENT_RUN / "corpus.jsonl")
        if r["scope"] == "unlabelled-address"
    }


def verified_photo(row, archive):
    left, top, right, bottom = row["bounds"]
    keys = corpus.tile_keys(row["bounds"])
    if [[x, y, archive.index[x, y][1]] for x, y in keys] != row["tiles"]:
        raise ValueError("Vicmap tile roster differs from enrolled address")
    im = Image.new("RGB", (right - left, bottom - top))
    for (x, y), tile in zip(keys, archive.workers.map(archive.tile, keys), strict=True):
        im.paste(tile, (256 * x - left, 256 * y - top))
    data = io.BytesIO()
    im.save(data, format="PNG", compress_level=2)
    if corpus.digest(data.getvalue()) != row["chipSha256"]:
        raise ValueError("Native archive and photographed training roof differ")
    return data.getvalue(), im.size


def stage():
    roofs = json.loads((OUT / "traces.json").read_bytes())["roofs"]
    rows = source_rows()
    archive = corpus.Archive()
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, SET)
    labels = {bundle.label_id(v["suffix"]) for v in fieldwork_graphs.LABELS}
    sources = {}
    try:
        for roof in roofs:
            pfi = roof["pfi"]
            row = rows[pfi]
            if (
                row["split"] != "train"
                or row["chipSha256"] != roof["sourceSha256"]
                or row["item"] != roof["parent"]
            ):
                raise ValueError("Wrong split, training roof, or source photo")
            data, (width, height) = verified_photo(row, archive)
            lines = [
                dict(
                    kind=k,
                    points=[roof["vertices"][a], roof["vertices"][b]],
                    confidence=c,
                    component=part,
                )
                for k, a, b, c, part in roof["folds"]
            ]
            marks = fieldwork_graphs.annotations(dict(lines=lines), width, height, bundle.project)
            for mark in marks:
                mark["properties"]["provenance"] = "AI Vicmap trace, unreviewed"
            version = corpus.digest(fw.canonical([roof, row["chipSha256"]]))[:12]
            uid = f"vicmap-folds-{pfi}-{version}"
            sha = row["chipSha256"]
            original = bundle._blob(data, "image/png", f"{SET}/{uid}/original.png")
            source = dict(**original, width=width, height=height, assets=[])
            # The entire registered Vicmap chip is the source frame; the older item has a different capture.
            frame = f"vicmap-z20-{row['bounds'][0]}-{row['bounds'][1]}-{width}-{height}"
            meta = dict(
                family=fw.ROOF_GRAPH_FAMILY,
                kind="review-proposal",
                schemaVersion=1,
                worklist="assisted-roof-graph",
                set=SET,
                trainingEligible=False,
                sceneId=frame,
                pfi=int(pfi),
                propertyId=roof["property"],
                physicalRoofId=f"{frame}/{pfi}",
                parentItemId=row["item"],
                priorSceneId=row["scene"],
                sourceCropSha256=sha,
                base=dict(imageSha256=sha),
                crop=dict(
                    x0=0,
                    y0=0,
                    width=width,
                    height=height,
                    sourceWidth=width,
                    sourceHeight=height,
                    sourceImageSha256=sha,
                ),
                nativeVicmap=dict(
                    layer="AERIAL_WM_256",
                    zoom=20,
                    worldPixelBounds=row["bounds"],
                    tiles=row["tiles"],
                ),
                drawingAuthor="AI",
                complete=False,
            )
            item = dict(
                id=uid,
                projectId=bundle.project,
                title=roof["address"] + " · Vicmap roof folds",
                status="unreviewed",
                adapter="image",
                source=source,
                tags=[SET, "assisted-roof-graph"],
                notes="AI trace on the native Vicmap aerial. Each stroke is editable. "
                + roof["notes"],
                annotations=marks,
                metadata=dict(addr=meta),
            )
            fw.check_item(item, labels)
            bundle.out_items.append(item)
            sources[uid] = dict(sha256=sha, tiles=row["tiles"])
    finally:
        archive.workers.shutdown()
    return Path(
        fw.write_bundle(bundle, sources, WORK / "fieldwork-stage", fieldwork_graphs.LABELS)["stage"]
    )


def assess(api, doc, note):
    for _ in range(3):
        if not any(
            r["reviewer"] == "codex" and r["notes"] == note for r in doc.get("agentReviews", [])
        ):
            code, body = api.rpc(
                "SaveAgentReview",
                dict(
                    itemId=doc["id"],
                    expectedRevision=doc["revision"],
                    reviewer="codex",
                    decision="uncertain",
                    notes=note,
                ),
            )
            if code == 409:
                doc = fetch(api, doc["id"])
                continue
            if code != 200:
                raise ValueError(f"Fieldwork could not append assessment ({code}): {body}")
        current = fetch(api, doc["id"])
        if not fw._same(human_state(doc), human_state(current)):
            raise ValueError("Human item state changed, reload before using this assessment")
        review = next(
            r for r in current["agentReviews"] if r["reviewer"] == "codex" and r["notes"] == note
        )
        if (
            review["trainingEligible"]
            or review["humanApproval"]
            or not fw._same(review["subject"], fw.agent_review_subject(current))
        ):
            raise ValueError("Unexpected Fieldwork assessment binding")
        return current, review["id"]
    raise ValueError("The Fieldwork item changed repeatedly")


def publish(path):
    api = client(writing=True)
    manifest = json.loads((path / "manifest.json").read_bytes())
    staged = [json.loads((path / "items" / (k + ".json")).read_bytes()) for k in manifest["items"]]

    def check(local, remote):
        md = dict(remote["metadata"]["addr"])
        md.pop("push", None)
        if not fw._same(md, local["metadata"]["addr"]) or not all(
            fw._same(local[k], remote.get(k))
            for k in (
                "source",
                "annotations",
                "notes",
                "status",
                "adapter",
                "title",
                "tags",
                "projectId",
            )
        ):
            raise ValueError("The hosted drawing has independent edits; preserve the existing item")

    for local in staged:
        code, body = api.rpc("GetItem", dict(id=local["id"]))
        if code == 200:
            check(local, body["item"])
        elif code != 404:
            raise ValueError(f"Cannot read Fieldwork item ({code})")
    receipt = fw.push(stage_dir=path, url=fw.DEFAULT_REMOTE_URL, client=api)
    if receipt["conflicts"] or set(receipt["items"]) != set(manifest["items"]):
        raise ValueError("Fieldwork returned an incomplete proposal batch")
    results = []
    for local in staged:
        doc = fetch(api, local["id"])
        check(local, doc)
        meta = doc["metadata"]["addr"]
        parent = fetch(api, meta["parentItemId"])
        source = doc["source"]
        url = fw.DEFAULT_REMOTE_URL + "/?project=" + fw.DEFAULT_PROJECT + "&item=" + doc["id"]
        note = "Visually traced the archived Vicmap roof in its native pixel frame. " + doc["notes"]
        doc, assessment = assess(api, doc, note)
        original, parent_assessment = assess(
            api,
            parent,
            "The separate Vicmap capture and editable AI ridge, hip and valley traces are at "
            + url
            + ". "
            + local["notes"],
        )
        width, height = source["width"], source["height"]
        restored = []
        for m in doc["annotations"]:
            props = m["properties"]
            points = np.asarray(m["geometry"]["coordinates"]) * [width, height]
            restored.append(
                dict(
                    id=m["id"],
                    kind=props["roofFeature"],
                    confidence=props["confidence"],
                    component=props["physicalComponent"],
                    points=points.round(6).tolist(),
                )
            )
        results.append(
            dict(
                pfi=str(meta["pfi"]),
                id=doc["id"],
                revision=doc["revision"],
                assessment=assessment,
                parent=parent["id"],
                parentRevision=original["revision"],
                parentAssessment=parent_assessment,
                status=doc["status"],
                sourceSha256=source["sha256"],
                url=url,
                author="AI",
                foldsComplete=False,
                humanTrainingEligible=meta["trainingEligible"],
                lines=restored,
            )
        )
    corpus.save(OUT / "fieldwork.json", dict(project=fw.DEFAULT_PROJECT, items=results))
    print(
        [(r["id"], r["revision"], dict(Counter(q["kind"] for q in r["lines"]))) for r in results],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    staged = stage()
    if args.publish:
        publish(staged)
    else:
        print(staged)

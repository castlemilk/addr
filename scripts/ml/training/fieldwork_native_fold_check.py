"""Bind three native Vicmap fold proposals to an evaluation roof and append per-line AI reviews."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old

OUT = Path("docs/mooroolbark-residential/vicmap-fold-recovery")
WORK = Path(".run/vicmap-fold-recovery")
TAG = "mooroolbark-native-fold-check"


def staged():
    review = json.loads((OUT / "native-review.json").read_bytes())
    row = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == review["id"])
    if row["split"] != "test" or row["chipSha256"] != review["sourceSha256"]:
        raise ValueError("Incorrect test roof or source")
    im = corpus.WORK / "chips" / (row["id"] + ".png")
    if old.sha(im) != row["chipSha256"]:
        raise ValueError("Native image changed")
    with Image.open(im) as src:
        w, h = src.size
    if [w, h] != [row["bounds"][2] - row["bounds"][0], row["bounds"][3] - row["bounds"][1]]:
        raise ValueError("Incorrect native frame")
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, TAG)
    sha = row["chipSha256"]
    uid = "vicmap-native-folds-" + row["id"] + "-" + corpus.digest(fw.canonical(review))[:10]
    source = dict(
        **bundle._blob(im.read_bytes(), "image/png", f"{TAG}/{uid}/original.png"),
        width=w,
        height=h,
        assets=[],
    )
    features = fieldwork_graphs.annotations(review, w, h, bundle.project)
    for mark, spec in zip(features, review["lines"], strict=True):
        mark["properties"].update(
            provenance="AI native Vicmap assessment", transferredMarkIndex=spec["priorMark"]
        )
    meta = dict(
        kind="review-proposal",
        family=fw.ROOF_GRAPH_FAMILY,
        reviewScope="roof-fold",
        schemaVersion=1,
        worklist="assisted-roof-graph",
        set=TAG,
        trainingEligible=False,
        sceneId=row["scene"],
        sourceObjectId=row["id"],
        physicalRoofId=row["scene"] + "/" + row["id"],
        addressId=review["addressId"],
        sourceCropSha256=sha,
        base=dict(imageSha256=sha, modelSignature=row["sourceSignature"]),
        originalReferenceSha256=row["reviewSha"],
        referenceFrameSha256=row["frame"],
        nativeVicmap=dict(
            layer="AERIAL_WM_256", zoom=20, worldPixelBounds=row["bounds"], tiles=row["tiles"]
        ),
        crop=dict(
            x0=0, y0=0, width=w, height=h, sourceWidth=w, sourceHeight=h, sourceImageSha256=sha
        ),
        drawingAuthor="AI",
        complete=False,
        split="evaluation-only",
    )
    item = dict(
        id=uid,
        projectId=bundle.project,
        title=review["address"] + " · native Vicmap · two ridges and central valley",
        adapter="image",
        status="unreviewed",
        source=source,
        annotations=features,
        metadata=dict(addr=meta),
        tags=[TAG, "assisted-roof-graph"],
        notes="Editable native-pixel check of three folds on the main roof. The central valley and its upper junction need human review. This partial drawing is reserved for evaluation.",
    )
    fw.check_item(item, {bundle.label_id(v["suffix"]) for v in fieldwork_graphs.LABELS})
    bundle.out_items.append(item)
    stage = fw.write_bundle(
        bundle,
        {uid: dict(sha256=sha, tiles=row["tiles"])},
        WORK / "fieldwork-stage",
        fieldwork_graphs.LABELS,
    )["stage"]
    return Path(stage), item, review


def check(remote, item):
    if (
        not fw._same(remote["source"], item["source"])
        or not fw._same(remote["annotations"], item["annotations"])
        or remote["metadata"]["addr"]["trainingEligible"]
    ):
        raise ValueError("Different source or independent annotation edits on the hosted item")


def publish():
    stage, item, _ = staged()
    api = client(writing=True)
    code, doc = api.rpc("GetItem", dict(id=item["id"]))
    if code == 200:
        check(doc["item"], item)
    elif code == 404:
        receipt = fw.push(stage_dir=stage, url=fw.DEFAULT_REMOTE_URL, client=api)
        if receipt["conflicts"] or set(receipt["items"]) != {item["id"]}:
            raise ValueError("Proposal conflict")
    else:
        raise ValueError("Could not read item")
    remote = fetch(api, item["id"])
    check(remote, item)
    print(remote["id"], remote["revision"], remote["source"]["sha256"], flush=True)


def assess():
    _, item, spec = staged()
    api = client(writing=True)
    before = fetch(api, item["id"])
    check(before, item)
    receipt = []
    for m, line in zip(item["annotations"], spec["lines"], strict=True):
        for _attempt in range(3):
            curr = fetch(api, item["id"])
            if not fw._same(human_state(curr), human_state(before)):
                raise ValueError("Human review changed during assessment")
            subject = fw.agent_review_subject(curr, m["id"])
            prior = next(
                (
                    a
                    for a in reversed(curr.get("agentReviews", []))
                    if a.get("annotationId") == m["id"] and a["reviewer"] == "codex"
                ),
                {},
            )
            if (
                prior.get("notes") == line["notes"]
                and prior["decision"] == line["decision"]
                and fw._same(prior["subject"], subject)
            ):
                break
            code, _ = api.rpc(
                "SaveAgentReview",
                dict(
                    itemId=curr["id"],
                    annotationId=m["id"],
                    expectedRevision=curr["revision"],
                    reviewer="codex",
                    decision=line["decision"],
                    notes=line["notes"],
                ),
            )
            if code not in (200, 409):
                raise ValueError(f"Assessment returned {code}")
        curr = fetch(api, item["id"])
        found = next(
            r
            for r in reversed(curr["agentReviews"])
            if r.get("annotationId") == m["id"]
            and r["reviewer"] == "codex"
            and r["notes"] == line["notes"]
            and r["decision"] == line["decision"]
        )
        if (
            not fw._same(found["subject"], subject)
            or found["trainingEligible"]
            or found["humanApproval"]
        ):
            raise ValueError("Unbound agent review")
        geom = next(a for a in curr["annotations"] if a["id"] == m["id"])["geometry"]["coordinates"]
        px = np.asarray(geom) * [curr["source"]["width"], curr["source"]["height"]]
        if not np.allclose(px, line["points"], rtol=0, atol=0.001):
            raise ValueError("Changed native coordinates")
        receipt.append(
            dict(
                id=m["id"],
                assessment=found["id"],
                decision=found["decision"],
                points=px.round(4).tolist(),
                priorMark=line["priorMark"],
                kind=line["kind"],
                confidence=line["confidence"],
            )
        )
    after = fetch(api, item["id"])
    if not fw._same(human_state(before), human_state(after)):
        raise ValueError("Human state changed")
    corpus.save(
        OUT / "fieldwork.json",
        dict(
            id=item["id"],
            roofId=spec["id"],
            project=fw.DEFAULT_PROJECT,
            revision=after["revision"],
            sourceSha256=after["source"]["sha256"],
            url=fw.DEFAULT_REMOTE_URL + "/?project=" + fw.DEFAULT_PROJECT + "&item=" + item["id"],
            scope="partial AI evaluation",
            trainingEligible=False,
            lines=receipt,
        ),
    )
    print(after["id"], after["revision"], [(r["id"], r["decision"]) for r in receipt])


def model_comparison():
    from .fieldwork_vicmap_folds import assess as save_assessment

    _, item, _ = staged()
    metrics = json.loads((OUT / "native-comparison.json").read_bytes())
    supported = metrics["scores"]["twoSupportedRidges"]
    local = supported["review"]
    baseline = supported["swiss"]
    valley = next(m for m in metrics["lines"] if m["arm"] == "review" and m["kind"] == "valley")
    valley_text = "matches" if valley["matched"] else "misses"
    note = (
        f"Against the two visible native ridge traces, Swiss matches {baseline['matched']} of 2 and covers "
        f"{baseline['coveredM']:.2f} m. The new review drawing matches {local['matched']} of 2 and covers "
        f"{local['coveredM']:.2f} of {local['markedM']:.2f} m. The earlier Vicmap model already matched "
        f"{supported['previous']['matched']} of the ridges. The new drawing {valley_text} the provisional "
        "central-return trace. Please check its upper junction and whether the seam is a valley. "
        "This is a local AI comparison on the saved photo; the signed human benchmark is scored separately."
    )
    api = client(writing=True)
    before = fetch(api, item["id"])
    check(before, item)
    after, assessment = save_assessment(api, before, note)
    check(after, item)
    corpus.save(
        OUT / "fieldwork-model-check.json",
        dict(
            item=item["id"],
            assessment=assessment,
            revision=after["revision"],
            status=after["status"],
            sourceSha256=after["source"]["sha256"],
            humanReview=human_state(after).get("status"),
            trainingEligible=False,
            notes=note,
        ),
    )
    print(item["id"], after["revision"], after["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["publish", "assess", "compare"])
    {"publish": publish, "assess": assess, "compare": model_comparison}[p.parse_args().mode]()

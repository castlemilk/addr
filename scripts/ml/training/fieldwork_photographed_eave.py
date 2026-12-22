"""Publish the verified native drawing as a new editable Fieldwork model proposal."""

from pathlib import Path

import numpy as np
from PIL import Image

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs as graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import canopy_eave_cases as cases
from . import evaluate_photographed_eave as study
from . import fieldwork_native_fold_check as prior
from .fieldwork_vicmap_folds import assess

TAG = "mooroolbark-vicmap-photographed-eave"


def publish():
    study.frozen()
    trial = cases.old
    src = cases.corpus.WORK / "chips" / (cases.FOCUS + ".png")
    digest = study.learn.sha(src)
    f = trial.read(cases.OUT / "greenville.json")
    previous = trial.read(cases.bound(cases.PARENT, "fieldwork.json"))
    if digest != f["chip"] or digest != previous["source"]:
        raise ValueError("The native aerial has changed")
    archived = next(
        r for r in cases.corpus.records(cases.OUT / "drawings.jsonl") if r["id"] == cases.FOCUS
    )
    live = study.predict(cases.FOCUS)
    if any(live[k] != archived[k] for k in ("after", "before", "edits", "chip", "exposedEnds")):
        raise ValueError("Direct native inference disagrees with the sealed drawing")
    line = live["after"][f["slot"]]
    if line["points"] != f["after"]["points"] or line["kind"] != "ridge" or not f["changes"]:
        raise ValueError("No revised central ridge to publish")
    change = next(q for q in f["changes"] if q["end"] == 1)
    if change["mode"] != "photographed":
        raise ValueError("The source model did not identify the photographed eave")
    model_sha = study.learn.sha(cases.OUT / "paired-policy.json")
    rid = (
        "vicmap-photographed-eave-"
        + cases.FOCUS
        + "-"
        + cases.corpus.digest(fw.canonical([digest, line, model_sha]))[:10]
    )
    api = client(writing=True)
    parent = fetch(api, previous["id"])
    if parent["source"]["sha256"] != digest:
        raise ValueError("Parent drawing uses a different photo")
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, TAG)
    with Image.open(src) as im:
        width, height = im.size
    source = dict(
        **bundle._blob(src.read_bytes(), "image/png", f"{TAG}/{rid}/original.png"),
        width=width,
        height=height,
        assets=[],
    )
    marks = graphs.annotations(
        dict(
            lines=[
                dict(
                    kind="ridge",
                    points=line["points"],
                    confidence="uncertain",
                    component="Central ridge to the photographed rear eave",
                )
            ]
        ),
        width,
        height,
        bundle.project,
    )
    marks[0]["properties"].update(
        provenance="Native Vicmap model",
        inferredEnds=line["inferredEnds"],
        exposedEavePixels=change["eavePixels"],
        trainingEligible=False,
    )
    md = dict(parent["metadata"]["addr"])
    for k in (
        "push",
        "extensionEvidence",
        "exposedEndEvidence",
        "continuationPolicy",
        "continuationWeightsSha256",
        "exposedEndSelectionSha256",
    ):
        md.pop(k, None)
    md.update(
        set=TAG,
        split="evaluation-only",
        trainingEligible=False,
        complete=False,
        parentProposalId=parent["id"],
        parentProposalRevision=parent["revision"],
        drawingsSha256=study.learn.sha(cases.OUT / "drawings.jsonl"),
        policySha256=model_sha,
        eaveEvidence=change,
        exposedEndEvidence=archived["exposedEnds"],
    )
    note = (
        f"The exposed rear roof edge on the original Vicmap aerial lies beyond the previous mapped edge. "
        f"Fitting that photographed edge puts the ridge end {f['rearChangeM']:.2f} m farther toward the tree. "
        f"The single ridge now measures {f['after']['drawnM']:.2f} m. "
        "The exposed section fixes the eave direction. Foliage hides the exact meeting point. "
        f"The proposed tip extends {f['after']['pastHumanM']:.2f} m beyond the earlier human mark along its axis."
    )
    item = dict(
        id=rid,
        projectId=bundle.project,
        adapter="image",
        status="unreviewed",
        source=source,
        annotations=marks,
        title="7 Greenville Street · ridge to the photographed rear eave",
        metadata=dict(addr=md),
        notes=note,
        tags=[TAG, "assisted-roof-graph"],
    )
    fw.check_item(item, {bundle.label_id(v["suffix"]) for v in graphs.LABELS})
    bundle.out_items.append(item)
    staging = fw.write_bundle(
        bundle,
        {rid: dict(sha256=digest, roof=cases.FOCUS)},
        cases.WORK / "fieldwork",
        graphs.LABELS,
    )
    code, doc = api.rpc("GetItem", dict(id=rid))
    if code == 404:
        result = fw.push(stage_dir=Path(staging["stage"]), url=fw.DEFAULT_REMOTE_URL, client=api)
        if result["conflicts"] or set(result["items"]) != {rid}:
            raise ValueError("Fieldwork proposal conflict")
    elif code == 200:
        prior.check(doc["item"], item)
    else:
        raise ValueError("Cannot read Fieldwork proposal")
    before = fetch(api, rid)
    prior.check(before, item)
    saved, assessment = assess(api, before, note)
    if (
        not fw._same(human_state(before), human_state(saved))
        or saved["source"]["sha256"] != digest
        or not np.allclose(
            np.array(saved["annotations"][0]["geometry"]["coordinates"]) * [width, height],
            line["points"],
            atol=1e-5,
        )
    ):
        raise ValueError("Fieldwork readback differs from the native drawing")
    receipt = dict(
        id=rid,
        revision=saved["revision"],
        assessment=assessment,
        previous=parent["id"],
        source=digest,
        status=saved["status"],
        trainingEligible=False,
        url=fw.DEFAULT_REMOTE_URL + "/?project=" + bundle.project + "&item=" + rid,
    )
    trial.corpus.save(cases.OUT / "fieldwork.json", receipt)
    print("Verified native Fieldwork drawing", rid, saved["revision"], flush=True)


if __name__ == "__main__":
    publish()

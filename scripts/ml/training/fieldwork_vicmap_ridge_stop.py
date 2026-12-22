"""Publish the measured native proposal separately from the existing human and model records."""

import json
from pathlib import Path

import numpy as np

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import draw_vicmap_ridge_overlap as draw
from . import fieldwork_native_fold_check as earlier
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .fieldwork_vicmap_folds import assess
from .fit_vicmap_ridge_stops import OUT, PARENT, WORK

TAG = "mooroolbark-vicmap-ridge-stops"


def publish():
    if draw.bound() != json.loads((OUT / "overlap-seal.json").read_bytes()):
        raise ValueError("Unsealed drawing")
    audit = json.loads((OUT / "cambridge.json").read_bytes())
    final = audit["overlap-stops"]
    tip = final["endpoint"]
    prev = audit["vicmap-checked"]["endpoint"]
    native = audit["native"]
    uid = audit["id"]
    img = corpus.WORK / "chips" / (uid + ".png")
    record = json.loads(sources.bound(PARENT, "fieldwork.json").read_bytes())
    api = client(writing=True)
    parent = fetch(api, record["id"])
    if (
        old.sha(img) != native["chip"]
        or parent["source"]["sha256"] != native["chip"]
        or parent["metadata"]["addr"]["sourceObjectId"] != uid
    ):
        raise ValueError("Wrong Fieldwork source")
    row = next(
        x
        for x in corpus.records(OUT / "overlap-drawings.jsonl")
        if x["id"] == uid and x["arm"] == "overlap-stops"
    )
    if not any(
        q["kind"] == "ridge" and np.allclose(q["points"], tip["points"], rtol=0, atol=1e-5)
        for q in row["lines"]
    ):
        raise ValueError("Drawn ridge missing from the sealed file")
    bundle = fw.SceneBundle(Path("."), parent["projectId"], TAG)
    weights = old.sha(OUT / "overlap-weights.npz")
    rid = (
        "vicmap-ridge-stop-"
        + uid
        + "-"
        + corpus.digest(fw.canonical([native["chip"], tip["points"], weights]))[:10]
    )
    w, h = [parent["source"][n] for n in ("width", "height")]
    source = dict(
        **bundle._blob(img.read_bytes(), "image/png", f"{TAG}/{rid}/original.png"),
        width=w,
        height=h,
        assets=[],
    )
    marks = fieldwork_graphs.annotations(
        dict(
            lines=[
                dict(
                    kind="ridge",
                    points=tip["points"],
                    confidence="uncertain",
                    component="Ridge from the projecting wing toward the main roof",
                )
            ]
        ),
        w,
        h,
        bundle.project,
    )
    marks[0]["properties"]["provenance"] = "Final learned overlap model on native Vicmap"
    note = (
        f"The upper end advances {tip['upperOverrunM']:.2f} m beyond the registered human bend, down from {prev['upperOverrunM']:.2f} m. "
        f"The drawing covers {final['match']['coveredM']:.2f} m of the {final['match']['markedM']:.2f} m mark. "
        f"The terminal points differ by {tip['upperPointErrorM']:.2f} m in the image plane. The original aerial shows the wing ridge. "
        "The exact turn near the main roof is faint. Three photo-registration windows put the historical image feature four pixels left and nine down on Vicmap. "
        "Please check where this span joins the next ridge on the native photo."
    )
    meta = dict(parent["metadata"]["addr"])
    meta.pop("push", None)
    meta.update(
        set=TAG,
        parentItemId=parent["id"],
        modelWeightsSha256=weights,
        drawingsSha256=old.sha(OUT / "overlap-drawings.jsonl"),
        drawingAuthor="model",
        complete=False,
        trainingEligible=False,
    )
    local = dict(
        id=rid,
        projectId=bundle.project,
        adapter="image",
        status="unreviewed",
        title="29 Cambridge Road · revised upper ridge stop · native Vicmap",
        tags=[TAG, "assisted-roof-graph"],
        source=source,
        annotations=marks,
        metadata=dict(addr=meta),
        notes=note,
    )
    fw.check_item(local, {bundle.label_id(v["suffix"]) for v in fieldwork_graphs.LABELS})
    bundle.out_items.append(local)
    manifest = fw.write_bundle(
        bundle,
        {rid: dict(sha256=old.sha(img), roof=uid)},
        WORK / "fieldwork-stage",
        fieldwork_graphs.LABELS,
    )
    code, doc = api.rpc("GetItem", dict(id=rid))
    if code == 404:
        result = fw.push(stage_dir=Path(manifest["stage"]), url=fw.DEFAULT_REMOTE_URL, client=api)
        if result["conflicts"] or set(result["items"]) != {rid}:
            raise ValueError("Conflicting Fieldwork item")
    elif code == 200:
        earlier.check(doc["item"], local)
    else:
        raise ValueError("Unable to read proposal")
    current = fetch(api, rid)
    earlier.check(current, local)
    result, assessment = assess(api, current, note)
    if not fw._same(human_state(result), human_state(current)) or result["source"][
        "sha256"
    ] != old.sha(img):
        raise ValueError("Unexpected state after assessment")
    link = fw.DEFAULT_REMOTE_URL + "/?project=" + bundle.project + "&item=" + rid
    corpus.save(
        OUT / "fieldwork.json",
        dict(
            id=rid,
            project=bundle.project,
            status=result["status"],
            revision=result["revision"],
            chip=native["chip"],
            assessment=assessment,
            humanApproved=False,
            trainingEligible=False,
            url=link,
            parent=parent["id"],
        ),
    )
    print(link, result["revision"], flush=True)


if __name__ == "__main__":
    publish()

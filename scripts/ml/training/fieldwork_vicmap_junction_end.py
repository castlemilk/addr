"""Publish the source-bound, editable experimental ridge and preserve all existing human edits."""

import json
from pathlib import Path

import numpy as np

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import check_vicmap_junction_edits as gate
from . import evaluate_vicmap_junction_ends as judge
from . import fieldwork_native_fold_check as earlier
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from .fieldwork_vicmap_folds import assess
from .vicmap_junction_sources import OUT, WORK

TAG = "mooroolbark-vicmap-junction-ends"


def stage():
    judge.verify()
    if json.loads((OUT / "checked-seal.json").read_bytes()) != {
        n: old.sha(p) for n, p in gate.frozen().items()
    }:
        raise ValueError("Changed final drawing")
    result = json.loads((OUT / "cambridge.json").read_bytes())
    _, parent, _ = earlier.staged()
    meta = parent["metadata"]["addr"]
    folder = corpus.WORK / "chips"
    uid = result["id"]
    image = folder / (uid + ".png")
    measure = result["comparison"]["vicmap-checked"]
    if (
        not measure["signed"]["matched"]
        or old.sha(image) != meta["sourceCropSha256"]
        or meta["sourceObjectId"] != uid
    ):
        raise ValueError("Unverified focus line or wrong native house")
    action = measure["nodeEdit"]
    pred = measure["signed"]["drawn"]
    confirmed = next(
        r
        for r in corpus.records(OUT / "checked-drawings.jsonl")
        if r["id"] == uid and r["arm"] == "vicmap-checked"
    )
    if not any(q["kind"] == "ridge" and np.allclose(q["points"], pred) for q in confirmed["lines"]):
        raise ValueError("The ridge was only a proposal")
    weight = old.sha(OUT / "termination-weights.npz")
    case_id = "vicmap-junction-" + uid + "-" + corpus.digest(fw.canonical([pred, weight]))[:10]
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, TAG)
    width, height = (parent["source"][k] for k in ("width", "height"))
    source = dict(
        **bundle._blob(image.read_bytes(), "image/png", f"{TAG}/{case_id}/original.png"),
        width=width,
        height=height,
        assets=[],
    )
    native_lines = dict(
        lines=[
            dict(
                kind="ridge",
                points=pred,
                confidence="uncertain",
                component="Ridge crossing the previously inferred hip",
            )
        ]
    )
    marks = fieldwork_graphs.annotations(native_lines, width, height, bundle.project)
    marks[0]["properties"]["provenance"] = (
        "Final learned junction drawing on the native Vicmap image"
    )
    item = dict(
        id=case_id,
        projectId=bundle.project,
        adapter="image",
        status="unreviewed",
        source=source,
        annotations=marks,
        title="29 Cambridge Road · recovered 3.43 m ridge · native Vicmap",
        tags=[TAG, "assisted-roof-graph"],
        metadata=dict(
            addr=dict(
                meta,
                set=TAG,
                drawingAuthor="model",
                complete=False,
                trainingEligible=False,
                parentItemId=parent["id"],
                modelWeightsSha256=weight,
                drawingsSha256=old.sha(OUT / "checked-drawings.jsonl"),
            )
        ),
        notes="This editable line is the model's final ridge. The registered human mark covers 3.43 m along its 4.96 m span. Check the end toward the main roof and whether a transverse hip is visible.",
    )
    fw.check_item(item, {bundle.label_id(lab["suffix"]) for lab in fieldwork_graphs.LABELS})
    bundle.out_items.append(item)
    manifest = fw.write_bundle(
        bundle,
        {case_id: dict(sha256=old.sha(image), roof=uid)},
        WORK / "fieldwork-stage",
        fieldwork_graphs.LABELS,
    )
    note = (
        f"The saved model drawing covers {measure['signed']['coveredM']:.2f} m of the signed {measure['signed']['markedM']:.2f} m ridge. "
        f"Its total drawn length is {measure['drawnM']:.2f} m. The crossing solver kept both ridge arms and dropped "
        "both arms of the competing inferred hip. Native roof texture supports the diagonal; the inspection has not established the precise upper endpoint or ruled out a short hip. Please check both on the original image."
    )
    if action["arms"] != [True, True, False, False]:
        raise ValueError("The proposed review no longer describes this junction")
    return Path(manifest["stage"]), item, note


def publish():
    directory, item, note = stage()
    api = client(writing=True)
    code, doc = api.rpc("GetItem", dict(id=item["id"]))
    if code == 404:
        receipt = fw.push(stage_dir=directory, url=fw.DEFAULT_REMOTE_URL, client=api)
        if receipt["conflicts"] or set(receipt["items"]) != {item["id"]}:
            raise ValueError("Conflicting Fieldwork proposal")
    elif code == 200:
        earlier.check(doc["item"], item)
    else:
        raise ValueError("Could not read the project item")
    before = fetch(api, item["id"])
    earlier.check(before, item)
    after, assessment = assess(api, before, note)
    earlier.check(after, item)
    if not fw._same(human_state(before), human_state(after)):
        raise ValueError("Existing human review changed")
    corpus.save(
        OUT / "fieldwork.json",
        dict(
            id=after["id"],
            project=after["projectId"],
            revision=after["revision"],
            status=after["status"],
            humanApproved=False,
            trainingEligible=False,
            assessment=assessment,
            chip=after["source"]["sha256"],
            url=fw.DEFAULT_REMOTE_URL + "/?project=" + after["projectId"] + "&item=" + after["id"],
        ),
    )
    print(after["id"], after["status"], after["revision"], flush=True)


if __name__ == "__main__":
    publish()

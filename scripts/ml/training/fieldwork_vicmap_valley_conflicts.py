"""Create one editable, source-bound review proposal showing the valley and the ridge it meets."""

import json
from pathlib import Path

from PIL import Image

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import evaluate_vicmap_valley_conflicts as evaluation
from . import fieldwork_native_fold_check as earlier
from . import guard_vicmap_valley_span as guard
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from .fieldwork_vicmap_folds import assess
from .vicmap_valley_conflict_data import OUT, WORK

TAG = "mooroolbark-vicmap-valley-conflicts"


def publish():
    evaluation.sanity()
    if guard.bindings() != json.loads((OUT / "span-seal.json").read_bytes()):
        raise ValueError("The published drawing must be frozen")
    info = json.loads((OUT / "cambridge.json").read_bytes())
    uid = info["id"]
    m = info["results"]["guarded"]
    event = m["matchingEdit"]
    row = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid)
    scene = json.loads((Path("data/scenes") / row["scene"] / "latest.json").read_bytes())
    image = corpus.WORK / "chips" / (uid + ".png")
    if (
        row["split"] != "test"
        or old.sha(image) != row["chipSha256"]
        or m["registeredPhoto"] != old.sha(image)
        or not m["signed"]["matched"]
        or not event
    ):
        raise ValueError("Wrong source, focus object, or missing final valley")
    recorded = next(
        r
        for r in corpus.records(OUT / "span-drawings.jsonl")
        if r["id"] == uid and r["arm"] == "guarded"
    )
    for q, i in [
        (event["valley"], event["duplicateIndex"]),
        (event["crossAfter"], event["crossIndex"]),
    ]:
        if recorded["lines"][i] != q:
            raise ValueError("Only saved final lines are editable")
    before = info["results"]["previous"]["signed"]["coveredM"]
    after = m["signed"]["coveredM"]
    marked = m["signed"]["markedM"]
    rid = (
        "vicmap-valley-joint-"
        + uid
        + "-"
        + corpus.digest(
            fw.canonical(
                [row["chipSha256"], event["valley"]["points"], event["crossAfter"]["points"]]
            )
        )[:10]
    )
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, TAG)
    with Image.open(image) as original:
        w, h = original.size
    src = dict(
        **bundle._blob(image.read_bytes(), "image/png", f"{TAG}/{rid}/original.png"),
        width=w,
        height=h,
        assets=[],
    )
    vals = [
        dict(kind=q["kind"], points=q["points"], confidence="uncertain", component=c)
        for q, c in [
            (event["valley"], "Right-hand re-entrant roof corner to ridge"),
            (event["crossAfter"], "Short roof ridge at the valley junction"),
        ]
    ]
    marks = fieldwork_graphs.annotations(dict(lines=vals), w, h, bundle.project)
    for q in marks:
        q["properties"]["provenance"] = (
            "Final Vicmap conflict model. Evaluation proposal on the original native image."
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
        sourceObjectId=uid,
        physicalRoofId=row["scene"] + "/" + uid,
        addressId=scene["address_id"],
        sourceCropSha256=row["chipSha256"],
        base=dict(imageSha256=row["chipSha256"], modelSignature=row["sourceSignature"]),
        originalReferenceSha256=row["reviewSha"],
        referenceFrameSha256=row["frame"],
        nativeVicmap=dict(
            layer="AERIAL_WM_256", zoom=20, worldPixelBounds=row["bounds"], tiles=row["tiles"]
        ),
        crop=dict(
            x0=0,
            y0=0,
            width=w,
            height=h,
            sourceWidth=w,
            sourceHeight=h,
            sourceImageSha256=row["chipSha256"],
        ),
        drawingAuthor="model",
        complete=False,
        split="evaluation-only",
        drawingsSha256=old.sha(OUT / "span-drawings.jsonl"),
        conflictsWeightsSha256=old.sha(OUT / "conflict-weights.npz"),
        attachmentWeightsSha256=old.sha(OUT / "attachment-weights.npz"),
    )
    note = (
        f"The valley at the right-hand roof return meets the short ridge at one point. Against the registered human edit, coverage increased from {before:.2f} m to {after:.2f} m of {marked:.2f} m. "
        f"The remaining {marked - after:.2f} m is at the ridge end of the mark. Check this junction and the lower eave endpoint on the original Vicmap pixels. The ridge and valley are editable separately."
    )
    item = dict(
        id=rid,
        projectId=bundle.project,
        adapter="image",
        status="unreviewed",
        title="24 Cambridge Road · valley and ridge at the right-hand roof return",
        tags=[TAG, "assisted-roof-graph"],
        source=src,
        annotations=marks,
        metadata=dict(addr=meta),
        notes=note,
    )
    fw.check_item(item, {bundle.label_id(label["suffix"]) for label in fieldwork_graphs.LABELS})
    bundle.out_items.append(item)
    stage = fw.write_bundle(
        bundle,
        {rid: dict(sha256=old.sha(image), roof=uid)},
        WORK / "fieldwork-stage",
        fieldwork_graphs.LABELS,
    )
    api = client(writing=True)
    code, existing = api.rpc("GetItem", dict(id=rid))
    if code == 404:
        receipt = fw.push(stage_dir=Path(stage["stage"]), url=fw.DEFAULT_REMOTE_URL, client=api)
        if receipt["conflicts"] or set(receipt["items"]) != {rid}:
            raise ValueError("Unexpected Fieldwork proposal conflict")
    elif code == 200:
        earlier.check(existing["item"], item)
    else:
        raise ValueError("Cannot read Fieldwork proposal")
    current = fetch(api, rid)
    earlier.check(current, item)
    updated, assessment = assess(api, current, note)
    if not fw._same(human_state(updated), human_state(current)) or updated["source"][
        "sha256"
    ] != old.sha(image):
        raise ValueError("Human state or imagery changed")
    result = dict(
        id=rid,
        project=bundle.project,
        revision=updated["revision"],
        status=updated["status"],
        assessment=assessment,
        chip=old.sha(image),
        trainingEligible=False,
        humanApproved=False,
        url=fw.DEFAULT_REMOTE_URL + "/?project=" + bundle.project + "&item=" + rid,
    )
    corpus.save(OUT / "fieldwork.json", result)
    print(result["url"], result["revision"], flush=True)


if __name__ == "__main__":
    publish()

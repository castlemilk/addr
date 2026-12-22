"""Stage a new, editable native proposal for the recovered Greenville crest."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import fieldwork_native_fold_check as prior
from . import guard_vicmap_fold_endpoints as stops
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from .fieldwork_vicmap_folds import assess
from .vicmap_rescue_roofs import OUT, WORK

FOCUS = "4fa078ff5ac6a8d4"
TAG = "mooroolbark-vicmap-fold-rescue"


def focus():
    root = stops.FINAL
    if stops.bindings() != json.loads((root / "seal.json").read_bytes()):
        raise ValueError("Unsealed endpoint drawing")
    ref = next(
        r
        for r in json.loads((root / "long-lines.json").read_bytes())["records"]
        if r["id"] == FOCUS and r["mark"] == 0
    )
    final = next(r for r in corpus.records(root / "drawings.jsonl") if r["id"] == FOCUS)
    measure = ref["arms"]["revised"]
    edit = next(
        e
        for e in final["edits"]
        if e["action"] == "merge"
        and e["after"]["kind"] == ref["kind"]
        and e["after"]["points"] == measure["drawn"]
    )
    r = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == FOCUS)
    photo = corpus.WORK / "chips" / (FOCUS + ".png")
    if not (
        r["split"] == "test"
        and r["scene"] == "house-25822"
        and r["chipSha256"] == old.sha(photo) == final["chip"] == ref["chip"]
        and measure["matched"]
        and any(x == edit["after"] for x in final["revised"])
    ):
        raise ValueError("Focus roof, drawing or photo differs from the registered human mark")
    return r, photo, ref, edit


def publish():
    row, photo, ref, edit = focus()
    before = ref["arms"]["previous"]
    now = ref["arms"]["revised"]
    image_sha = old.sha(photo)
    weights = old.sha(OUT / "move-weights.npz")
    rid = (
        "vicmap-ridge-run-"
        + FOCUS
        + "-"
        + corpus.digest(fw.canonical([image_sha, edit["after"], weights]))[:10]
    )
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, TAG)
    with Image.open(photo) as im:
        w, h = im.size
    src = dict(
        **bundle._blob(photo.read_bytes(), "image/png", f"{TAG}/{rid}/original.png"),
        width=w,
        height=h,
        assets=[],
    )
    annot = dict(
        kind="ridge",
        points=edit["after"]["points"],
        confidence="uncertain",
        component="Long central ridge beside the solar panels",
    )
    marks = fieldwork_graphs.annotations(dict(lines=[annot]), w, h, bundle.project)
    marks[0]["properties"]["provenance"] = (
        "Model proposal from the archived Vicmap aerial. Hold out of training."
    )
    scene = json.loads((Path("data/scenes") / row["scene"] / "latest.json").read_bytes())
    meta = dict(
        kind="review-proposal",
        family=fw.ROOF_GRAPH_FAMILY,
        reviewScope="roof-fold",
        worklist="assisted-roof-graph",
        schemaVersion=1,
        set=TAG,
        split="evaluation-only",
        trainingEligible=False,
        complete=False,
        drawingAuthor="model",
        sourceObjectId=FOCUS,
        sceneId=row["scene"],
        physicalRoofId=row["scene"] + "/" + FOCUS,
        addressId=scene["address_id"],
        sourceCropSha256=image_sha,
        referenceFrameSha256=row["frame"],
        originalReferenceSha256=row["reviewSha"],
        base=dict(imageSha256=image_sha, modelSignature=row["sourceSignature"]),
        drawingsSha256=old.sha(stops.FINAL / "drawings.jsonl"),
        moveWeightsSha256=weights,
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
            sourceImageSha256=image_sha,
        ),
    )
    t = np.asarray(ref["points"])
    delta = t[1] - t[0]
    axis = delta / np.linalg.norm(delta)
    pp = np.asarray(now["drawn"])
    pp = pp[np.argsort(pp @ axis)]
    gaps = (pp - t) @ axis * row["g"]
    note = (
        f"The model joins two end-to-end ridge fragments beside the solar panels. The registered human ridge measures {now['markedM']:.2f} m. "
        f"Coverage rises from {before['coveredM']:.2f} m to {now['coveredM']:.2f} m. The model ends {gaps[0]:.2f} m short toward the road and {-gaps[1]:.2f} m short at the other end along the human mark. "
        "Please check both tips on this native photograph. The panels and the small highlight near the far end make the precise endpoints difficult to see."
    )
    local = dict(
        id=rid,
        projectId=bundle.project,
        adapter="image",
        status="unreviewed",
        title="7 Greenville Street · continuous central roof ridge",
        source=src,
        annotations=marks,
        metadata=dict(addr=meta),
        tags=[TAG, "assisted-roof-graph"],
        notes=note,
    )
    fw.check_item(local, {bundle.label_id(label["suffix"]) for label in fieldwork_graphs.LABELS})
    bundle.out_items.append(local)
    stage = fw.write_bundle(
        bundle,
        {rid: dict(sha256=image_sha, roof=FOCUS)},
        WORK / "fieldwork-stage",
        fieldwork_graphs.LABELS,
    )
    api = client(writing=True)
    code, existing = api.rpc("GetItem", dict(id=rid))
    if code == 404:
        receipt = fw.push(stage_dir=Path(stage["stage"]), url=fw.DEFAULT_REMOTE_URL, client=api)
        if receipt["conflicts"] or set(receipt["items"]) != {rid}:
            raise ValueError("Conflicting proposal")
    elif code == 200:
        prior.check(existing["item"], local)
    else:
        raise ValueError("Could not read proposal")
    current = fetch(api, rid)
    prior.check(current, local)
    after, assessment = assess(api, current, note)
    if (
        not fw._same(human_state(after), human_state(current))
        or after["source"]["sha256"] != image_sha
    ):
        raise ValueError("Human state or native photo changed")
    result = dict(
        id=rid,
        project=bundle.project,
        status=after["status"],
        revision=after["revision"],
        chip=image_sha,
        assessment=assessment,
        trainingEligible=False,
        url=fw.DEFAULT_REMOTE_URL + "/?project=" + bundle.project + "&item=" + rid,
    )
    corpus.save(stops.FINAL / "fieldwork.json", result)
    print(result["url"], after["revision"], flush=True)


if __name__ == "__main__":
    publish()

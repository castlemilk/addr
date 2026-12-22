"""Save the extended native ridge as an editable, source-bound Fieldwork review proposal."""

from pathlib import Path

from PIL import Image

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from . import fieldwork_native_fold_check as prior
from . import finish_vicmap_canopy_ridge as finish
from . import learn_vicmap_ridge_continuation as trial
from .evaluate_vicmap_ridge_continuation import FOCUS
from .fieldwork_vicmap_folds import assess

TAG = "mooroolbark-vicmap-ridge-continuation"


def publish():
    if trial.bindings() != trial.read(trial.OUT / "seal.json") or finish.bindings() != trial.read(
        finish.OUT / "seal.json"
    ):
        raise ValueError("Study has changed")
    ref = trial.read(finish.OUT / "greenville.json")
    new = finish.predict(FOCUS)
    row = next(r for r in trial.corpus.records(finish.OUT / "drawings.jsonl") if r["id"] == FOCUS)
    if any(new[k] != row[k] for k in ("before", "after", "edits", "exposedEnds", "chip", "g")):
        raise ValueError("Native inference does not agree with the sealed drawing")
    slot = ref["slot"]
    move = next(q for q in row["edits"] if q["slot"] == slot)
    clear = next(q for q in row["exposedEnds"] if q["slot"] == slot)
    previous = trial.read(trial.roofs.sources.bound(trial.PARENT, "endpoint-check/fieldwork.json"))
    photo = trial.corpus.WORK / "chips" / (FOCUS + ".png")
    chip = trial.fit.old.sha(photo)
    if chip != ref["chip"] or chip != row["chip"] or chip != previous["chip"]:
        raise ValueError("Native image changed")
    api = client(writing=True)
    parent = fetch(api, previous["id"])
    if parent["source"]["sha256"] != chip:
        raise ValueError("Old Fieldwork proposal has another image")
    line = row["after"][slot]
    if (
        line["kind"] != "ridge"
        or line["points"] != ref["after"]["points"]
        or len(line.get("inferredEnds", [])) != 1
    ):
        raise ValueError("Expected one extended, identified ridge end")
    signature = trial.fit.old.sha(trial.OUT / "weights.npz")
    rid = (
        "vicmap-canopy-ridge-"
        + FOCUS
        + "-"
        + trial.corpus.digest(fw.canonical([chip, line, signature]))[:10]
    )
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, TAG)
    with Image.open(photo) as im:
        w, h = im.size
    src = dict(
        **bundle._blob(photo.read_bytes(), "image/png", TAG + "/" + rid + "/original.png"),
        width=w,
        height=h,
        assets=[],
    )
    annotation = dict(
        kind="ridge",
        points=line["points"],
        confidence="uncertain",
        component="Central ridge to the rear eave beside the tree",
    )
    marks = fieldwork_graphs.annotations(dict(lines=[annotation]), w, h, bundle.project)
    marks[0]["properties"].update(
        provenance="Native Vicmap model with inferred tree-side endpoint",
        inferredEnds=line["inferredEnds"],
        exposedEaveEnd=line["exposedEaveEnd"],
        trainingEligible=False,
    )
    meta = dict(parent["metadata"]["addr"])
    meta.pop("push", None)
    meta.update(
        set=TAG,
        split="evaluation-only",
        trainingEligible=False,
        complete=False,
        parentProposalId=parent["id"],
        parentProposalRevision=parent["revision"],
        drawingsSha256=trial.fit.old.sha(finish.OUT / "drawings.jsonl"),
        continuationWeightsSha256=signature,
        continuationPolicy=trial.read(trial.OUT / "policy.json")["selected"],
        extensionEvidence=move,
        exposedEndSelectionSha256=trial.fit.old.sha(finish.OUT / "selection.json"),
        exposedEndEvidence=clear,
    )
    note = (
        "The central crease continues past the point where the earlier outline turns toward the tree. "
        f"The model follows the same straight ridge for another {move['distanceM']:.2f} m and projects the visible rear eave to meet it. "
        f"The proposed tree-side end is {ref['after']['treeTipAlongHumanM']:.2f} m past the earlier human mark along its axis. "
        f"At the street end the photographed eave adds {clear['distanceM']:.2f} m. "
        f"The complete proposed ridge measures {ref['after']['drawnM']:.2f} m. "
        "Foliage partly hides the rear meeting point. Please check that tip on the native Vicmap aerial."
    )
    local = dict(
        id=rid,
        projectId=bundle.project,
        adapter="image",
        status="unreviewed",
        source=src,
        annotations=marks,
        title="7 Greenville Street · ridge beyond the tree-side outline",
        metadata=dict(addr=meta),
        notes=note,
        tags=[TAG, "assisted-roof-graph"],
    )
    fw.check_item(local, {bundle.label_id(label["suffix"]) for label in fieldwork_graphs.LABELS})
    bundle.out_items.append(local)
    stage = fw.write_bundle(
        bundle,
        {rid: dict(sha256=chip, roof=FOCUS)},
        trial.WORK / "fieldwork",
        fieldwork_graphs.LABELS,
    )
    code, doc = api.rpc("GetItem", dict(id=rid))
    if code == 404:
        receipt = fw.push(stage_dir=Path(stage["stage"]), url=fw.DEFAULT_REMOTE_URL, client=api)
        if receipt["conflicts"] or set(receipt["items"]) != {rid}:
            raise ValueError("Fieldwork proposal conflict")
    elif code == 200:
        prior.check(doc["item"], local)
    else:
        raise ValueError("Could not read proposal")
    item = fetch(api, rid)
    prior.check(item, local)
    after, assessment = assess(api, item, note)
    if not fw._same(human_state(item), human_state(after)) or after["source"]["sha256"] != chip:
        raise ValueError("Human state or source changed")
    trial.corpus.save(
        trial.OUT / "fieldwork.json",
        dict(
            id=rid,
            status=after["status"],
            revision=after["revision"],
            source=chip,
            assessment=assessment,
            previous=parent["id"],
            url=fw.DEFAULT_REMOTE_URL + "/?project=" + bundle.project + "&item=" + rid,
            trainingEligible=False,
        ),
    )
    print(rid, after["revision"], flush=True)


if __name__ == "__main__":
    publish()

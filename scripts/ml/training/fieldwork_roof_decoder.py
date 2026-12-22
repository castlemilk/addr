"""Stage direct traces in the original wider Vicmap frame. Create proposals only, with readback."""

import argparse
import json
from pathlib import Path

import numpy as np
from shapely import Polygon, box

from .. import fieldwork_review as fw
from ..commercial_outline_corrections import client
from ..experiments.roof_benchmark import fieldwork_graphs as graphs
from ..experiments.roof_benchmark.shop_batch_fieldwork import fetch, human_state
from .capture_roof_decoder import OUT, WORK, read
from .fieldwork_vicmap_folds import assess
from .inventory_roof_decoder import INDEX, PARENTS

SET = "vicmap-eave-retrace-20261216"
TITLES = {
    250: "21A Sweetland Road",
    224: "Unit 3, 63 Cambridge Road",
    76: "Whole courtyard building",
    199: "Courtyard building, west wing",
    213: "Linked tan roofs",
    243: "Long white roofs, north",
    0: "Long white roofs, south",
    227: "16A Greenville Street",
    241: "26 Reay Road",
    248: "9 Bathurst Street",
}
QUALITY = {"H": "high", "M": "medium", "L": "low"}


def native(r, row):
    pts = np.asarray(row["xy"], float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Trace format")
    coords = np.column_stack([pts, np.ones(len(pts))]) @ np.array(r["mat"]).T
    p = Polygon(coords)
    if not p.is_valid or p.area <= 1 or not box(0, 0, r["w"], r["h"]).covers(p):
        raise ValueError((r["id"], p.bounds, r["w"], r["h"]))
    return coords.round(5).tolist()


def stage(ids, label):
    bundle = fw.SceneBundle(Path("."), fw.DEFAULT_PROJECT, SET)
    allowed = {bundle.label_id("roof-eave")}
    entries = {r["id"]: r for r in read(INDEX)}
    annotations = read(WORK / "direct.json")
    sources = {}
    for number in ids:
        r = entries[number]
        parent = read(PARENTS / f"{number}.json")
        orig = parent["metadata"]["addr"]
        if (
            r["base"] != orig["base"]["imageSha256"]
            or r["code"] != parent["id"]
            or r["scene"] != orig["sceneId"]
        ):
            raise ValueError(("Changed origin", number))
        row = annotations[str(number)]
        coord = native(r, row)
        w, h = r["w"], r["h"]
        points = dict(ring=coord, confidence="visible" if row["confidence"] == "H" else "uncertain")
        marks = graphs.annotations(dict(eave=points), w, h, bundle.project)
        data = Path(r["path"]).read_bytes()
        sha = fw.sha256(data)
        if sha != r["sha"] or fw.png_size(data) != (w, h):
            raise ValueError(number)
        uid = (
            "vicmap-eave-"
            + str(number)
            + "-"
            + fw.sha256(fw.canonical([sha, r["code"], coord, SET]))[:14]
        )
        blob = bundle._blob(data, "image/png", f"{SET}/{uid}/original.png")
        original = dict(**blob, width=w, height=h, assets=[])
        x, y = r["origin"]
        scene = f"vicmap-z20-{x}-{y}-{w}-{h}"
        target = (
            orig.get("sourceObjectId")
            or orig.get("featureId")
            or (orig.get("objectIds") or [r["code"]])[0]
        )
        meta = dict(
            family=fw.ROOF_GRAPH_FAMILY,
            kind="review-proposal",
            set=SET,
            schemaVersion=1,
            reviewScope="roof-eave",
            trainingEligible=False,
            worklist="assisted-roof-graph",
            parentItemId=parent["id"],
            parentRevision=parent["revision"],
            priorSceneId=orig["sceneId"],
            priorImageSha256=r["base"],
            sceneId=scene,
            physicalRoofId=f"{scene}/{target}",
            sourceObjectId=target,
            sourceCropSha256=sha,
            base=dict(imageSha256=sha, modelSignature=orig["base"]["modelSignature"]),
            crop=dict(
                x0=0, y0=0, width=w, height=h, sourceWidth=w, sourceHeight=h, sourceImageSha256=sha
            ),
            nativeVicmap=dict(
                layer="AERIAL_WM_256", zoom=20, worldPixelBounds=[x, y, x + w, y + h]
            ),
            drawingAuthor="AI",
            complete=False,
            traceMethod="Direct visual trace on the Vicmap aerial",
            traceConfidence=QUALITY[row["confidence"]],
            benchmarkRole="replay",
            reviewNumber=number,
        )
        title = TITLES.get(number, orig["sceneId"])
        item = dict(
            id=uid,
            projectId=bundle.project,
            title=f"{number or '031'} · {title} · Eave retrace",
            status="unreviewed",
            adapter="image",
            source=original,
            tags=[SET, "assisted-roof-graph"],
            metadata=dict(addr=meta),
            notes="AI redraw on the wider Vicmap aerial. "
            + QUALITY[row["confidence"]].capitalize()
            + " visual confidence. "
            + row["note"],
            annotations=marks,
        )
        fw.check_item(item, allowed)
        bundle.out_items.append(item)
        sources[uid] = dict(
            sha256=sha, parent=parent["id"], revision=parent["revision"], source=r["path"]
        )
    path = Path(
        fw.write_bundle(
            bundle,
            sources,
            WORK / ("stage-" + label),
            [q for q in graphs.LABELS if q["suffix"] == "roof-eave"],
        )["stage"]
    )
    return path, bundle.out_items


def verify(item, current):
    meta = dict(current["metadata"]["addr"])
    meta.pop("push", None)
    if not fw._same(meta, item["metadata"]["addr"]) or any(
        not fw._same(item[k], current.get(k))
        for k in (
            "annotations",
            "status",
            "source",
            "title",
            "adapter",
            "notes",
            "tags",
            "projectId",
        )
    ):
        raise ValueError(("Preserve separate Fieldwork change", item["id"]))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("ids")
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    ids = list(map(int, args.ids.split(",")))
    if len(set(ids)) != len(ids) or not args.label.isalnum():
        raise ValueError("Batch identity")
    path, items = stage(ids, args.label)
    print(path, len(items))
    if not args.publish:
        return
    api = client(writing=True)
    if api.rpc("GetInfo", {})[0] != 200:
        raise ValueError("GetInfo")

    def preflight(item):
        addr = item["metadata"]["addr"]
        original = read(PARENTS / f"{addr['reviewNumber']}.json")
        current = fetch(api, addr["parentItemId"])
        if not fw._same(human_state(current), human_state(original)):
            raise ValueError(("Parent changed", current["id"]))
        code, data = api.rpc("GetItem", dict(id=item["id"]))
        if code == 200:
            verify(item, data["item"])
        elif code != 404:
            raise ValueError(("Read error", code))

    for item in items:
        preflight(item)
    receipt = fw.push(stage_dir=path, url=fw.DEFAULT_REMOTE_URL, client=api)
    if receipt["conflicts"] or set(receipt["items"]) != {r["id"] for r in items}:
        raise ValueError("Incomplete proposal push")
    receipts = OUT / "fieldwork"
    receipts.mkdir(exist_ok=True)
    for item in items:
        a = item["metadata"]["addr"]
        n = a["reviewNumber"]
        current = fetch(api, item["id"])
        verify(item, current)
        src = item["source"]
        code, _, blob = api.request("GET", src["url"])
        if code != 200 or fw.sha256(blob) != src["sha256"]:
            raise ValueError(("Photo mismatch", n))
        url = (
            fw.DEFAULT_REMOTE_URL
            + "/?project="
            + fw.DEFAULT_PROJECT
            + "&tag="
            + SET
            + "&item="
            + item["id"]
        )
        prior = read(PARENTS / f"{n}.json")
        note = (
            "I traced the roof on the wider source aerial. "
            + item["notes"]
            + " Editable proposal for review at "
            + url
        )
        before = fetch(api, prior["id"])
        if not fw._same(human_state(prior), human_state(before)):
            raise ValueError("Parent changed")
        newer, review = assess(api, before, note)
        result = dict(
            id=item["id"],
            number=n,
            url=url,
            revision=current["revision"],
            parent=prior["id"],
            agentReview=review,
            photo=src["sha256"],
            drawing=fw.sha256(fw.canonical(item["annotations"])),
            confidence=a["traceConfidence"],
            humanStateUnchanged=fw._same(human_state(newer), human_state(prior)),
            trainingEligible=False,
        )
        f = receipts / f"{n}.json"
        if not f.exists():
            with f.open("x") as out:
                json.dump(result, out)
        if read(f) != result:
            raise ValueError("Readback differed")
        print(n, result["id"])


if __name__ == "__main__":
    main()

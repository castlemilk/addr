"""Recover the detector trace present at the time of each initial review proposal."""

import json

import numpy as np
from shapely.geometry import Polygon

from . import check_eave_choice as prior
from . import mooroolbark_vicmap_corpus as vic
from .annotate_shadow_eaves import save_frozen
from .eave_return_samples import OUT
from .predict_shadow_eaves import digest, read


def first_rows():
    file = vic.WORK / "mooroolbark-review-history.json"
    prior.verify(file, read(prior.OUT / "local.json")["history"])
    items = {}
    for event in read(file)["changes"]:
        if event["kind"] == "item" and event["operation"] == "create":
            rec = event["document"]
            if rec["revision"] != 1:
                raise ValueError("Not an initial proposal")
            items.setdefault(event["id"], rec)
    return items


def detector(row, initial):
    m = initial["metadata"]["addr"]
    v = m["base"]
    if m["sceneId"] != row["scene"] or v["imageSha256"] != row["sourceFrame"]:
        raise ValueError("Changed source frame")
    anns = [
        a
        for a in initial["annotations"]
        if a["id"].startswith("cur-") and a["geometry"]["type"] == "Polygon"
    ]
    if len(anns) != 1:
        return None
    a = anns[0]
    src = a["properties"]["addr"]
    if src.get("geometry_reviewed") or not src["source"].startswith("sam"):
        return None
    scene = vic.frame(m["sceneId"], v["modelSignature"], v["imageSha256"])
    rings = [
        (vic.world(line, scene) - np.array(row["bounds"][:2])).round(5).tolist()
        for line in vic.norm_geometry(a, m)
    ]
    outline = Polygon(rings[0], rings[1:])
    if not outline.is_valid or outline.is_empty:
        return None
    return dict(
        ring=rings[0],
        holes=rings[1:],
        frame=row["sourceFrame"],
        photo=row["image"]["sha256"],
        source=src["source"],
        revision=1,
    )


if __name__ == "__main__":
    items = first_rows()
    data = {r["id"]: detector(r, items[r["id"]]) for r in read(prior.OUT / "local-inputs.json")}
    path = OUT / "guides.json"
    save_frozen(path, (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode())
    print(len(data), sum(bool(r) for r in data.values()), digest(path))

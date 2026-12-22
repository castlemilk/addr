"""Bind the old Fieldwork records to the wider Vicmap images. No correction labels for inference."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon

from .. import fieldwork_review as fw
from .capture_roof_decoder import WORK, digest, read
from .judge_corner_anchors import DETAIL
from .run_corner_anchors import PRED, io

INDEX = WORK / "catalog.json"
PARENTS = WORK / "parents"


def catalog():
    p = {r["code"]: r for r in read(PRED) if r["kind"] == "local"}
    origin = read(io.REG)
    ranks = [250, 224, 76, 199, 212, 213, 243, 89, 145, 175, 231, 236, 227, 238, 241, 248]
    numbered = read(DETAIL)
    items = []
    for group in ["edited", "accepted"]:
        for row in numbered[group]:
            k = row["code"]
            n = row["number"] or 0
            r = p.pop(k)
            photo = r["photo"]
            if digest(photo["path"]) != photo["sha256"]:
                raise ValueError(k)
            with Image.open(photo["path"]) as im:
                w, h = im.size
            shape = Polygon(*r["shapes"]["before"])
            corners = np.array(shape.minimum_rotated_rectangle.exterior.coords)[:4]
            u = corners[1] - corners[0]
            theta = float((np.arctan2(u[1], u[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
            rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            size = max(np.ptp(corners @ rot, axis=0))
            mat = np.column_stack(
                [rot * (size / 142), corners.mean(0) - rot @ np.full(2, 100.0 * size / 142)]
            )
            items.append(
                dict(
                    id=n,
                    code=k,
                    group=group,
                    path=str(Path(photo["path"]).resolve().relative_to(Path.cwd())),
                    sha=photo["sha256"],
                    w=w,
                    h=h,
                    mat=mat.tolist(),
                    angle=theta,
                    g=r["g"],
                    origin=origin[k]["origin"],
                    base=origin[k]["source"],
                    scene=origin[k]["scene"],
                )
            )
    if p:
        raise ValueError("Incomplete")
    return sorted(
        items,
        key=lambda r: (
            ranks.index(r["id"]) if r["id"] in ranks else 999,
            r["group"] != "edited",
            r["id"],
        ),
    )


def fetch(r):
    path = PARENTS / (str(r["id"]) + ".json")
    if path.is_file():
        return
    api = fw.Client(fw.DEFAULT_REMOTE_URL, fw.guard_origin(fw.DEFAULT_REMOTE_URL, True), timeout=18)
    for _ in range(2):
        try:
            code, d = api.rpc("GetItem", dict(id=r["code"]))
            if code == 200:
                item = d["item"]
                if item["projectId"] != fw.DEFAULT_PROJECT or item["id"] != r["code"]:
                    raise ValueError("Mismatch")
                with path.open("x") as f:
                    json.dump(item, f)
                if item["metadata"]["addr"]["base"]["imageSha256"] != r["base"]:
                    print(r["id"], "old source changed")
                return
            print(r["id"], code)
            if code < 500:
                return
        except (TimeoutError, OSError):
            continue


if __name__ == "__main__":
    PARENTS.mkdir(exist_ok=True)
    items = catalog()
    if not INDEX.exists():
        with INDEX.open("x") as f:
            json.dump(items, f)
    if read(INDEX) != items:
        raise ValueError("Source drift")
    api = fw.Client(fw.DEFAULT_REMOTE_URL, fw.guard_origin(fw.DEFAULT_REMOTE_URL, True))
    assert api.rpc("GetInfo", {})[0] == 200
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(fetch, items))
    print(len(list(PARENTS.glob("*.json"))))

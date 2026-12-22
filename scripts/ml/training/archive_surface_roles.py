"""Additional, previously visited H22–H25 sites. No target outlines here."""

import cv2
import torch
from shapely import Polygon

from .extract_surface_roles import emb, encode
from .predict_surface_roles import LOCK
from .reserve_surface_roles import (
    OUT,
    SPLIT,
    WORK,
    digest,
    files,
    prev,
    read,
    seal,
    tile_keys,
    verify,
)

ARCHIVE = WORK / "archive.json"
RECORD = OUT / "archive.json"


def main():
    verify()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    roles = read(SPLIT)["roles"]
    inventory = read(prev.base.parent.base.PRIOR / "split.json")["rows"]
    used = {key for k in roles for key in tile_keys(inventory[k]["bounds"])}
    dataset = read(prev.base.INPUT)
    rows = {}
    inputs = []
    nets = emb.load(3)
    for k, r in dataset["rows"].items():
        if k != r["source"] or dataset["photos"][k]["role"] != "previous":
            continue
        photo = dataset["photos"][k]
        if used.intersection(tile_keys(photo["bounds"])) or digest(photo["photo"]) != photo["sha"]:
            raise ValueError(k)
        inputs.extend([photo["photo"], prev.sam(photo)])
        rows[k] = encode(emb.scene(photo), nets, Polygon(*r["start"]), r["g"])
    assert len(rows) == 14
    seal(ARCHIVE, rows)
    seal(
        RECORD,
        dict(
            files=files(
                __file__,
                SPLIT,
                prev.base.INPUT,
                ARCHIVE,
                LOCK,
                OUT / "scope.md",
                OUT / "scores.json",
                *inputs,
            )
        ),
    )
    print(sorted(rows))


if __name__ == "__main__":
    main()

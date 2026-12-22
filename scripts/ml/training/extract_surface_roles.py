"""Measure each region once. The local branch only sees the native chip and the start."""

import cv2
import torch
from shapely import Polygon

from .. import surface_roles as roles
from . import embed_eave_context as emb
from .data_level_contours import dump
from .reserve_surface_roles import LABELS, OUT, PACKET, SPLIT, WORK, files, read, seal, verify

DATA = WORK / "development-scenes.json"
LOCAL = WORK / "local-scenes.json"
RECORD = OUT / "extract.json"


def encode(sc, net, p, g):
    row = roles.describe(sc, emb.maps(net, sc, p), p, g)
    for region in row["regions"]:
        region["shape"] = dump(region["shape"])
    row.update(start=dump(p), g=g)
    return row


def main():
    verify()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    nets = [emb.load(i) for i in range(4)]
    folds = read(emb.first.META)["folds"]
    dev = read(LABELS)
    rows = {}
    for i, (k, r) in enumerate(dev["rows"].items()):
        fold = folds[r["sha"]] if r["role"] == "train" else 3
        assert (fold == 3) == (r["role"] == "calibration")
        net = nets[fold]
        sc = emb.scene(r)
        g = r["g"]
        p = Polygon(*r["full"])
        view = roles.register(sc, p, g)
        c = roles.colour(sc.im)
        examples = [
            dict(
                appearance=t["appearance"],
                weight=t["weight"],
                visual={
                    name: float(val)
                    for name, val in roles.appearance(c, Polygon(*t["shape"]), g, view).items()
                },
            )
            for t in r["readings"]
        ]
        frames = {x["mode"]: Polygon(*x["start"]) for x in dev["raw"] if x["id"] == k}
        frames.update(intact=p, stripped=Polygon(*r["primary"]))
        rows[k] = dict(
            visual=examples, frames={mode: encode(sc, net, a, g) for mode, a in frames.items()}
        )
        if i % 20 == 0:
            print("development", i, k)
    seal(DATA, rows)
    local = read(PACKET)
    bank = {}
    for i, (k, r) in enumerate(local["rows"].items()):
        sc = emb.scene(local["photos"][k])
        bank[k] = encode(sc, nets[3], Polygon(*r["start"]), r["g"])
        if i % 50 == 0:
            print("local", i, k)
    seal(LOCAL, bank)
    seal(RECORD, dict(files=files(__file__, roles.__file__, DATA, LOCAL, SPLIT)))
    print(len(rows), len(bank), sum(len(v["regions"]) for v in bank.values()))


if __name__ == "__main__":
    main()

"""Additional regression panel on previously traced sites and their archived perturbations."""

import pickle

import cv2
import torch

from . import offer_eave_context as offer
from .reserve_eave_context import BANKS, WORK, base, confirm, files, read, sam, seal, verify

CACHE = WORK / "panel.pkl"
MANIFEST = WORK / "panel.json"


def panel():
    packet = read(base.INPUT)
    photos = {k: p for k, p in packet["photos"].items() if p["role"] == "previous"}
    rows = {k: r for k, r in packet["rows"].items() if r["source"] in photos}
    assert len(photos) == 14 and len(rows) == 231
    assert all(read(base.SPLIT)["roles"][k] == "check" for k in photos)
    return rows, photos


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    verify()
    confirm(read(offer.MANIFEST)["files"])
    rows, photos = panel()
    banks = [pickle.loads(path.read_bytes()) for path in BANKS]
    out = offer.collect(
        rows, {k: photos[r["source"]] for k, r in rows.items()}, banks, offer.emb.load(3)
    )
    offer.save(CACHE, out)
    seal(
        MANIFEST,
        dict(
            files=files(
                CACHE, __file__, base.INPUT, offer.MANIFEST, *[sam(z) for z in photos.values()]
            )
        ),
    )


if __name__ == "__main__":
    main()

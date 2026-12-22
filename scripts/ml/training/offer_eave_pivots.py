"""Propose eaves using only the ungraded start, neighbouring outlines and unchanged imagery."""

import pickle

import cv2
from shapely import Polygon
from shapely.affinity import translate

from .. import eave_chains as chains
from . import train_eave_pivots as trained
from .data_level_contours import dump
from .offer_run_offsets import safety
from .packet_eave_pivots import EXTRA
from .reserve_eave_pivots import INPUT, OUT, WORK, files, read, seal, verify

BANK = WORK / "proposals.pkl"
LOCK = OUT / "offers.json"


def main():
    verify()
    cv2.setNumThreads(1)
    model = trained.load(3)
    base = read(INPUT)
    rows = base["rows"] | read(EXTRA)
    offers = {}
    count = 0
    for source, record in base["photos"].items():
        keys = [k for k, v in rows.items() if v["source"] == source]
        if not keys:
            continue
        frame = trained.src.photo(record)
        for key in keys:
            row = rows[key]
            p = Polygon(*row["start"])
            neighbours = [
                translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in row["peers"]
            ]
            out = chains.generate(p, frame, row["g"], model)
            offers[key] = [
                dict(
                    kind=o.kind,
                    x=o.x,
                    shape=dump(o.poly),
                    block=safety(p, o.poly, row["g"], neighbours),
                )
                for o in out
            ]
            count += len(out)
            if len(offers) % 100 == 0:
                print(len(offers), count)
    assert rows.keys() == offers.keys()
    if not BANK.exists():
        BANK.write_bytes(pickle.dumps(offers, protocol=5))
    elif pickle.loads(BANK.read_bytes()) != offers:
        raise ValueError("Proposals changed")
    seal(
        LOCK,
        dict(
            count=count,
            rows=len(rows),
            files=files(
                BANK,
                trained.META,
                INPUT,
                EXTRA,
                chains.__file__,
                __file__,
                chains.features.__code__.co_filename,
                safety.__code__.co_filename,
            ),
        ),
    )
    print(len(rows), count)


if __name__ == "__main__":
    main()

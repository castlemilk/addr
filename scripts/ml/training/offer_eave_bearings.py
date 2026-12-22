"""Propose geometry from the native crop. Do not use the benchmark labels or group tags."""

import pickle
from collections import defaultdict

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from .. import eave_bearings as geom
from . import train_eave_pivots as first
from .data_level_contours import dump
from .offer_run_offsets import safety
from .reserve_eave_bearings import INPUT, OUT, WORK, files, read, seal, verify

BANK = WORK / "options.pkl"
TRACE = OUT / "image-fit.json"
LOCK = OUT / "options-lock.json"


def offer(r, frame, g, net, rows):
    if abs(r["g"] - g) > 1e-8:
        raise ValueError("Image scale mismatch")
    peers = [translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in r["peers"]]
    p = Polygon(*r["start"])
    fit, opts = geom.candidates(p, frame, g, net)
    stats = dict(
        mapDegrees=float(np.rad2deg(fit.angle)),
        photoDegrees=float(np.rad2deg(fit.photo)),
        strength=fit.consensus,
        shiftM=fit.shift.tolist(),
        support=fit.support.tolist(),
        count=len(opts),
        neighbours=len(peers),
    )
    return stats, [
        dict(kind=kind, shape=dump(q), x=x, block=safety(p, q, g, peers)) for kind, q, x in opts
    ]


def main():
    verify()
    cv2.setNumThreads(1)
    packet = read(INPUT)
    rows = packet["rows"]
    by = defaultdict(list)
    for k, v in rows.items():
        by[v["source"]].append(k)
    net = first.load(3)
    stats = {}
    bank = {}
    for source, keys in by.items():
        w = packet["photos"][source]
        frame = first.src.photo(w)
        for k in keys:
            stats[k], bank[k] = offer(rows[k], frame, w["g"], net, rows)
            if len(stats) % 60 == 1:
                print(len(stats), k)
    if not BANK.exists():
        BANK.write_bytes(pickle.dumps(bank, protocol=5))
    elif pickle.loads(BANK.read_bytes()) != bank:
        raise ValueError("Options changed on reload")
    seal(TRACE, stats)
    seal(
        LOCK,
        dict(
            n=sum(map(len, bank.values())),
            files=files(
                INPUT, BANK, TRACE, __file__, first.META, geom.__file__, safety.__code__.co_filename
            ),
        ),
    )
    print(len(stats), read(LOCK)["n"])


if __name__ == "__main__":
    main()

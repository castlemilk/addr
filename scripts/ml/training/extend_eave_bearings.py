"""Frozen side-completion model. Additional free endpoints have no vote in the decision."""

import pickle
from collections import Counter

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import (
    challenge_eave_bearings as test,
)
from . import (
    predict_eave_bearings as prior,
)
from . import (
    spanfit_eave_bearings as fit,
)
from .data_level_contours import dump
from .offer_run_offsets import safety
from .reserve_eave_bearings import INPUT, OUT, WORK, confirm, files, read, seal

LOCK = OUT / "side-lock.json"
BANK = WORK / "sides.pkl"
PRED = WORK / "side-output.json"


def signature():
    return files(
        INPUT,
        fit.RULE,
        prior.LOCK,
        prior.proposals.TRACE,
        PRED,
        BANK,
        __file__,
        test.EXTRA,
        test.GOLD,
        test.__file__,
        prior.D / "results_eave_bearings.py",
    )


def replay():
    prior.check()
    confirm(read(prior.LOCK)["files"])
    confirm(read(fit.RULE)["files"])
    rules = read(fit.RULE)
    net = pickle.loads(fit.MODEL.read_bytes())
    t = rules["validation"]["threshold"]
    frames = read(prior.proposals.TRACE)
    rows = read(INPUT)["rows"] | read(test.EXTRA)
    bank = {}
    for k, r in rows.items():
        p = Polygon(*r["start"])
        g = r["g"]
        near = [translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in r["peers"]]
        bank[k] = [
            dict(kind="side", shape=dump(q), x=x, block=safety(p, q, g, near))
            for q, x in fit.span.profiles(p, g)
        ]
    fit.corner.rate([dict(offers=v) for v in bank.values()], rules["names"], net)
    output = {}
    for k, r in rows.items():
        os = bank[k]
        sel = max(range(len(os)), key=lambda j: os[j]["score"], default=None)
        block = "no side"
        if sel is not None:
            o = os[sel]
            block = o["block"] or ("low support" if o["score"] < t else "")
        index = None if block else sel
        # These are diagnostic variants only. Their indices cannot enter the automatic drawing.
        if k in frames:
            p = Polygon(*r["start"])
            for q in fit.span.free_ends(p, r["g"], np.deg2rad(frames[k]["photoDegrees"])):
                os.append(
                    dict(kind="free", shape=dump(q), block="diagnostic only", score=None, risk=None)
                )
        output[k] = dict(
            picks=dict(learned=sel, final=index),
            reason=block or "side",
            final=os[index]["shape"] if index is not None else r["start"],
            scores=[[o["score"], o["risk"]] for o in os],
        )
    prior.resolve(rows, output)
    return output, bank


def main():
    output, bank = replay()
    if not BANK.exists():
        BANK.write_bytes(pickle.dumps(bank, protocol=5))
    elif pickle.loads(BANK.read_bytes()) != bank:
        raise ValueError("Different options")
    seal(PRED, output)
    seal(LOCK, dict(files=signature()))
    print(len(output), Counter(z["reason"] for z in output.values()))


if __name__ == "__main__":
    main()

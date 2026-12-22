"""A separate locked replay of the two-sided opening rule, including unchanged negatives."""

from pathlib import Path

from .. import roof_bounded_returns as guard
from . import judge_local_returns as previous
from . import select_local_returns as first
from .reserve_local_returns import OUT, WORK, check, digest, read, save

PRED = WORK / "bounded.json"
LOCK = OUT / "bounded-lock.json"


def freeze():
    check()
    first.inp.init()
    if digest(first.LOCK) != previous.FIXED or read(first.LOCK)["files"] != first.signature():
        raise ValueError("Trial drift")
    source = read(first.PRED)
    margin = read(first.LOCK)["calibration"]["chosen"]
    for group, items in source.items():
        for t, (r, (p, g, d), options) in zip(items, first.pairs(group), strict=True):
            output, status = guard.predict(p, g, d, options, margin)
            if (
                t["code"] != r["code"]
                or (first.inp.source.poly(t["shapes"]["after"]) ^ output["first"]).area * g * g
                > 0.00001
            ):
                raise ValueError("Not paired")
            t["firstStatus"] = t["status"]
            t["status"] = status
            t["shapes"] = {k: first.inp.source.dump(v) for k, v in output.items()}
    save(PRED, source)
    save(LOCK, dict(margin=margin, files=signature()))


def signature():
    return {
        str(f): digest(f)
        for f in [Path(__file__), Path(guard.__file__), first.LOCK, PRED, previous.REPORT]
    }


if __name__ == "__main__":
    freeze()

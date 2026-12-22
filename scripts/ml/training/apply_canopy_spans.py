"""Apply the canopy-specific route to unlabeled proposals. No access to the review file."""

import pickle
from collections import Counter
from pathlib import Path

from . import predict_canopy_spans as first
from . import route_canopy_spans as route
from .reserve_canopy_spans import INPUT, OUT, WORK, confirm, files, read, seal

DRAW = WORK / "routed.json"
LOCK = OUT / "routed-lock.json"


def signature():
    return files(
        DRAW, __file__, Path(__file__).with_name("compare_canopy_spans.py"), route.RULE, first.LOCK
    )


def verify():
    first.check()
    if read(first.LOCK)["files"] != first.signature():
        raise ValueError("First-stage lock")
    confirm(read(route.RULE)["files"])
    confirm(read(route.rough.LOCK)["files"])


def choose(data, net, limit, initial):
    routed = [route.packet(r) for r in data]
    ranks = route.train.rank(net, routed)
    keep = {}
    for r, order in zip(routed, ranks, strict=True):
        case = r["key"] + "/" + r["mode"]
        first_choice = initial[case]["picks"]["combined"]
        if first_choice is not None and r["options"][first_choice]["veto"]:
            first_choice = None
        idx, why = route.train.decide(r, order, limit, False)
        if not order and r["options"]:
            why = "no obstructed span"
        picks = dict(filtered=first_choice, routed=idx)
        drawings = {
            k: r["start"] if j is None else r["options"][j]["shape"] for k, j in picks.items()
        }
        keep[case] = dict(
            key=r["key"],
            ranks=order[:5],
            available=len(order),
            picks=picks,
            drawings=drawings,
            reason=why,
        )
    return keep


def predict():
    verify()
    limit = read(route.RULE)["chosen"]["threshold"]
    net = pickle.loads(route.PARAM.read_bytes())
    rows = read(INPUT)["rows"]
    out = {}
    initial = read(first.PRED)
    for mode in ("local", "archive"):
        data = [
            {k: r[k] for k in ("key", "mode", "start", "options")}
            for r in read(first.collect.bank(mode))
        ]
        out[mode] = choose(data, net, limit, initial[mode])
    for method in ("filtered", "routed"):
        edits = {
            z["key"]: dict(
                final=z["drawings"][method], reason="", picks=dict(final=z["picks"][method])
            )
            for z in out["local"].values()
        }
        first.collision.resolve(rows, edits)
        for key, e in edits.items():
            if not e["reason"]:
                continue
            z = out["local"][key + "/local"]
            z["picks"][method] = None
            z["drawings"][method] = e["final"]
            if method == "routed":
                z["reason"] = e["reason"]
    return out


def main():
    output = predict()
    seal(DRAW, output)
    seal(LOCK, dict(files=signature()))
    print(Counter(x["reason"] for x in output["local"].values()))


if __name__ == "__main__":
    main()

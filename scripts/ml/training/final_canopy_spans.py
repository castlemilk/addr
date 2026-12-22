"""Freeze support-aware inference on the same proposal banks before grading."""

import pickle
from collections import Counter
from pathlib import Path

from . import apply_canopy_spans as stage
from . import outer_canopy_spans as outer
from .reserve_canopy_spans import INPUT, OUT, WORK, confirm, files, read, seal

LOCK = OUT / "exterior-lock.json"
FINAL = WORK / "exterior.json"


def signature():
    return files(
        __file__, FINAL, stage.LOCK, outer.RULE, Path(__file__).with_name("grade_canopy_spans.py")
    )


def check():
    stage.verify()
    confirm(read(outer.RULE)["files"])
    if read(stage.LOCK)["files"] != stage.signature():
        raise ValueError("Route drift")


def predict():
    check()
    data = read(stage.DRAW)
    net = pickle.loads(outer.PARAM.read_bytes())
    threshold = read(outer.RULE)["chosen"]["threshold"]
    out = {}
    for mode in ("local", "archive"):
        rows = [
            outer.prepare({k: r[k] for k in ("key", "mode", "start", "options")})
            for r in read(stage.first.collect.bank(mode))
        ]
        orders = outer.score(net, rows)
        decisions = {}
        for r, order in zip(rows, orders, strict=True):
            case = r["key"] + "/" + r["mode"]
            previous = data[mode][case]
            guarded = previous["picks"]["routed"]
            if guarded is not None and r["options"][guarded]["veto"]:
                guarded = None
            idx, why = outer.route.train.decide(r, order, threshold, False)
            if not order:
                why = "protect recess" if previous["available"] else previous["reason"]
            picks = dict(guard=guarded, final=idx)
            shapes = {
                k: r["start"] if i is None else r["options"][i]["shape"] for k, i in picks.items()
            }
            decisions[case] = dict(
                key=r["key"],
                picks=picks,
                reason=why,
                drawings=shapes,
                eligible=len(order),
                ranks=order[:5],
                eligibleIndices=[j["index"] for j in order],
            )
        out[mode] = decisions
    world = read(INPUT)["rows"]
    for kind in ("guard", "final"):
        edits = {
            r["key"]: dict(final=r["drawings"][kind], picks=dict(final=r["picks"][kind]), reason="")
            for r in out["local"].values()
        }
        stage.first.collision.resolve(world, edits)
        for key, v in edits.items():
            if not v["reason"]:
                continue
            r = out["local"][key + "/local"]
            r["picks"][kind] = None
            r["drawings"][kind] = v["final"]
            if kind == "final":
                r["reason"] = v["reason"]
    return out


def main():
    output = predict()
    seal(FINAL, output)
    seal(LOCK, dict(files=signature()))
    print(Counter(x["reason"] for x in output["local"].values()))


if __name__ == "__main__":
    main()

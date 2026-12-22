"""Freeze all final rings and the unused alternative before reading human marks."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import blend_eave_fascia as blend
from . import challenge_eave_shadow_join as parent
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_eave_fascia import CHECK, OUT, REPLAY, SPLIT, WORK, check

LOCK = OUT / "lock.json"
PRED = WORK / "predictions.json"
LOCAL = OUT / "local.json"


def signature():
    check()
    parent.first.verify()
    if parent.signatures() != read(parent.LOCK):
        raise ValueError("Stale parent")
    blend.load()
    return {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("judge_eave_fascia.py"),
            Path(parent.judge.prior.__file__),
            Path(parent.judge.grade.__code__.co_filename),
            SPLIT,
            blend.SPEC,
            LOCAL,
            PRED,
            old.LEVELS,
        ]
    }


def decide(r, rgb, base, trial):
    rec = parent.pair(r, rgb, *base)
    vote = blend.choose(rec, rgb, trial)
    selected = vote["action"] == "draw"
    return dict(input=rec, decision=vote, ring=rec["after"] if selected else rec["before"])


def forecast():
    check()
    base = parent.paired.load()
    trial = blend.load()
    groups = {"local": []}
    benchmark = read(parent.OUTPUT)
    for (row, prior, guide, rgb), expected in zip(
        parent.first.bound_inputs(), benchmark["local"], strict=True
    ):
        r = parent.first.decision.perimeter(row, prior, guide, rgb)
        out = decide(r, rgb, base, trial)
        if out["input"] != expected:
            raise ValueError("Changed local forecast")
        groups["local"].append(out)
    levels = read(old.LEVELS)
    for k in (*REPLAY, *CHECK):
        group = []
        for x, r in zip(old.source(k), levels[k], strict=True):
            if (x["id"], x["image"]["sha256"], x["metresPerPixel"]) != (
                r["code"],
                r["sha"],
                r["g"],
            ):
                raise ValueError("Input mismatch")
            pair = parent.first.stress(x, Polygon(x["eave"]["ring"], x["eave"]["holes"]))
            if pair:
                rgb = np.asarray(archive.bank.image(x))
                group.extend(decide(s, rgb, base, trial) for s in pair)
        if k in REPLAY and [r["input"] for r in group] != benchmark[k]:
            raise ValueError("Changed previous output")
        groups[k] = group
        print(k, len(group) // 2, flush=True)
    return groups


def freeze():
    groups = forecast()
    save(PRED, groups)
    save(LOCAL, groups["local"])
    save(LOCK, signature())
    print(digest(LOCK))


if __name__ == "__main__":
    freeze()

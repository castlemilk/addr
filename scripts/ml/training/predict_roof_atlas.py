"""Sealed predictions. No assessment reads or test-dependent routing."""

from itertools import chain
from pathlib import Path
from unittest.mock import patch

import cv2
import torch

from .. import roof_atlas as atlas
from . import predict_eave_observer as p
from . import shift_eave_observer as shift
from . import train_roof_atlas as train
from .capture_roof_atlas import OUT, WORK, digest, read, verify

LOCK = OUT / "predictions-lock.json"
PRED = WORK / "events.json"
SELECTED = WORK / "selected.json"
CAT = WORK / "catalog.json"
RULES = OUT / "calibration.json"


class Engine(p.Observer):
    def __init__(self):
        self.stats = p.SIDE.fit.load_stats()
        self.nets = dict(
            old_rgb=p.fit.net("rgb"),
            old_sam=p.fit.net("features"),
            rgb=train.load("rgb"),
            sam=train.load("features"),
        )


def bindings():
    verify()
    files = read(train.FIT)["files"]
    if any(digest(f) != h for f, h in files.items()):
        raise ValueError("Unpaired fit")
    src = [
        Path(__file__),
        Path(atlas.__file__),
        Path(__file__).with_name("capture_roof_atlas.py"),
        Path(__file__).with_name("prepare_roof_atlas.cjs"),
        train.FIT,
        SELECTED,
        CAT,
        OUT / "plan.md",
        p.PRED,
        shift.LOCK,
    ]
    for arm, h in read(train.FIT)["arms"].items():
        f = train.MODELS / (arm + ".pt")
        if digest(f) != h["model"]:
            raise ValueError("Changed weight")
        src.append(f)
    for row in read(CAT).values():
        src.extend([row["photo"], WORK / "features" / (row["sha"] + ".npz")])
    return files | {str(f): digest(f) for f in src}


def predict(engine, item, rules, fresh):
    code, kind, img, roof, g, key, _ = item
    pairs, heads = engine.infer(img, roof, g, key, True)
    size = img.shape[1::-1]
    drawings = dict(before=p.run.io.dump(roof))
    stages = {}
    pairs["paired"] = p.combo(pairs, rules["paired"]["chosen"]["tolerance"])
    for tag, pair in pairs.items():
        for suffix, floor in [("", 0.0), ("_auto", rules[tag]["chosen"]["floor"])]:
            z = p.run.apply(roof, size, g, pair, floor)
            drawings[tag + suffix] = p.run.io.dump(z)
            stages[tag + suffix] = p.events.explain(roof, g, pair, floor, size, z)
    vote = shift.shift_vote(heads["sam"], heads["rgb"])
    shifted, reason = shift.apply(roof, size, g, vote, rules["shift"]["floor"])
    drawings["shift"] = p.run.io.dump(shifted)
    # Isolate the geometry intervention from both weight changes and translation.
    clean = atlas.straight_runs(roof, g)
    status = "unchanged"
    drawings["straight"] = p.run.io.dump(clean)
    drawings["refit"] = drawings["sam"]
    if not clean.equals_exact(roof, 1e-7):
        updated, _ = engine.infer(img, clean, g, key)
        final = p.run.apply(clean, size, g, updated["sam"], 0)
        status = p.events.explain(clean, g, updated["sam"], 0, size, final)["reason"]
        drawings["refit"] = p.run.io.dump(final)
    return dict(
        code=code,
        kind=kind,
        g=g,
        sha=key,
        drawings=drawings,
        heads=heads,
        stages=stages,
        size=size,
        fresh=fresh,
        refit=status,
        shift=dict(vote=vote, status=reason, shape=drawings["shift"]),
    )


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    before = bindings()
    engine = Engine()
    rules = p.calibrate(engine)
    rules["shift"] = read(shift.LOCK)["chosen"]
    train.seal(RULES, rules)
    parent = {(r["code"], r["kind"]): r for r in read(p.PRED)}
    rows = []
    for item in chain(p.BASE.local(), p.BASE.development("check"), p.transfer()):
        r = predict(engine, item, rules, False)
        prev = parent.pop((r["code"], r["kind"]))
        if r["sha"] != prev["sha"] or r["g"] != prev["g"]:
            raise ValueError("Original image drift")
        for tag in ["sam", "rgb", "sam_auto", "rgb_auto"]:
            if not p.run.io.poly(prev["drawings"][tag]).equals_exact(
                p.run.io.poly(r["drawings"]["old_" + tag]), 1e-7
            ):
                raise ValueError("Changed parent " + str(r["code"]))
        rows.append(r)
    with (
        patch.object(p.fit, "CAT", CAT),
        patch.object(p, "SELECTED", SELECTED),
        patch.object(p.fit, "WORK", WORK),
    ):
        for item in p.transfer():
            rows.append(predict(engine, item, rules, True))
    if (
        parent
        or len(rows) != 264
        or len({(r["kind"], r["code"]) for r in rows}) != len(rows)
        or bindings() != before
    ):
        raise ValueError("Input drift")
    train.seal(PRED, rows)
    train.seal(
        LOCK, dict(files=before, predictions=digest(PRED), rules=digest(RULES), count=len(rows))
    )
    print("Verified prior and sealed", len(rows))


if __name__ == "__main__":
    main()

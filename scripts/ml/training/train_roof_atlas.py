"""Retrain the same two eave heads with isolated new ACT labels; never write parent weights."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import torch

from . import train_eave_observer as prior
from .capture_roof_atlas import OUT, PARENT, digest, read, verify

FIT = OUT / "fit.json"
MARKS = OUT / "annotations.json"
MODELS = Path("data/training/roof-surfaces/20261217-roof-atlas")
seal = prior.seal


def load(tag, root=MODELS):
    model = prior.side.EaveNet(tag == "features")
    model.load_state_dict(torch.load(root / (tag + ".pt"), map_location="cpu", weights_only=True))
    return model.eval()


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    verify()
    prior.side.fit.splits()
    sources = prior.sources()
    previous = read(prior.FIT)
    fresh = read(MARKS)["rows"]
    used = {r["source"] for r in read(prior.MARKS)["rows"]}
    fresh_keys = {r["source"] for r in fresh}
    if (
        fresh_keys & used
        or len(fresh_keys) != 10
        or len(fresh) != 76
        or any(not k.startswith("act23-") or sources[k]["role"] != "train" for k in fresh_keys)
    ):
        raise ValueError("Not the unused development crops")
    stats = prior.side.fit.load_stats()
    old, ids, _ = prior.extra(stats, sources)
    if ids != previous["added"]:
        raise ValueError("Changed labels")
    with patch.object(prior, "MARKS", MARKS):
        new, more, excluded = prior.extra(stats, sources)
    if set(ids) & set(more) or len(new) != 5 * len(more):
        raise ValueError("Duplicate labels")
    train = prior.side.build("train", stats)
    validation = prior.side.build("calibration", stats)
    if len(validation) != 115 or len(train) + len(old) != 532 * 5:
        raise ValueError("Input count")
    data = torch.cat([train, old, new])
    MODELS.mkdir(exist_ok=True)
    print("Training", len(data) // 5, "eaves including", len(more), "new")
    # Scope both run paths to the trainer invocation. The previous trial is the comparison here.
    old_loader = partial(load, root=prior.WORK)
    with patch.object(prior, "WORK", MODELS), patch.object(prior.side, "load", old_loader):
        result = {arm: prior.train_model(arm, data, validation) for arm in prior.ARMS}
    for k, r in result.items():
        old_arm = previous["arms"][k]
        if old_arm["epochs"][old_arm["selected"] - 1]["signedM"] != r["old"]["signedM"]:
            raise ValueError("Baseline drift")
    paths = [
        PARENT,
        prior.FIT,
        prior.MARKS,
        MARKS,
        Path(__file__),
        prior.side.fit.STATS,
        *[prior.WORK / "features" / (sources[k]["sha"] + ".npz") for k in sorted(fresh_keys)],
    ]
    seal(
        FIT,
        dict(
            files={str(f): digest(f) for f in paths},
            trainRoofs=151,
            edges=len(data) // 5,
            newEdges=more,
            excluded=excluded,
            validation=previous["validation"],
            arms=result,
        ),
    )


if __name__ == "__main__":
    main()

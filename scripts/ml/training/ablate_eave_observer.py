"""Calibration-only weight interventions. Never write to any checkpoint or use test labels."""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import train_eave_observer as fit
from .capture_eave_observer import OUT, digest, read


def describe(r):
    return {key: r[key] for key in ["loss", "mae", "p90", "failures"]}


def experiment(arm, val, info):
    newer = fit.net(arm)
    earlier = fit.side.load(arm)
    current = newer.state_dict()
    parent = earlier.state_dict()
    result = fit.validate(newer, val)
    if result["signedM"] != info["epochs"][info["selected"] - 1]["signedM"]:
        raise ValueError("Wrong validation replay")
    rows = []
    for name in info["layers"]:
        prefix = name.rsplit(".", 1)[0]
        # Bias travels with its layer. Each swap starts from the identical new state.
        model = fit.side.EaveNet(arm == "features")
        model.load_state_dict(
            {k: (parent[k] if k.startswith(prefix + ".") else t) for k, t in current.items()}
        )
        trial = fit.validate(model.eval(), val)
        values = []
        for i, (a, b) in enumerate(zip(result["signedM"], trial["signedM"], strict=True)):
            if a != b:
                values.append(dict(index=i, original=a, swap=b))
        rows.append(
            dict(
                layer=prefix,
                **describe(trial),
                changed=values,
                deltaM=trial["mae"] - result["mae"],
                fixed=sum(abs(u["original"]) > 0.35 >= abs(u["swap"]) for u in values),
                lost=sum(abs(u["original"]) <= 0.35 < abs(u["swap"]) for u in values),
            )
        )
    return dict(current=describe(result), old=describe(fit.validate(earlier, val)), swaps=rows)


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    meta = read(fit.FIT)
    val = fit.side.build("calibration", fit.side.fit.load_stats())
    if len(val) != len(meta["validation"]):
        raise ValueError("Denominator")
    arms = {}
    for tag in fit.ARMS:
        info = meta["arms"][tag]
        if digest(fit.WORK / (tag + ".pt")) != info["model"]:
            raise ValueError(tag)
        arms[tag] = experiment(tag, val, info)
        print(tag, [(a["layer"], round(a["mae"], 3), a["failures"]) for a in arms[tag]["swaps"]])
    # Review queue is calibration evidence only. The fixed roof IDs never become gradient examples.
    queue = []
    for i, k in enumerate(meta["validation"]):
        row = {}
        for arm, info in meta["arms"].items():
            errs = np.abs([epoch["signedM"][i] for epoch in info["epochs"]])
            row[arm] = dict(
                failedEpochs=int((errs > 0.35).sum()), chosen=float(errs[info["selected"] - 1])
            )
        if max(r["failedEpochs"] for r in row.values()) >= 16:
            queue.append(dict(edge=k, **row))
    fit.seal(
        OUT / "ablation.json",
        dict(
            validation=len(val),
            cohort="calibration",
            fit=digest(fit.FIT),
            files={str(Path(__file__)): digest(__file__)},
            arms=arms,
            persistent=queue,
        ),
    )


if __name__ == "__main__":
    main()

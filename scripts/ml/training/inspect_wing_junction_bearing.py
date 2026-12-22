"""Separate automatic acceptance from an image-only fit to a reviewer-selected branch."""

import json

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon

from .. import wing_crease_agreement as agreement
from .. import wing_crease_fit as fit
from .. import wing_valley_spans as old
from . import check_wing_junction_choice as report
from .small_eave_returns import write
from .train_wing_junction_choice import WORK


def inspect():
    oldp = next(
        q
        for q in map(
            json.loads, (report.previous.WORK / "predictions.jsonl").read_text().splitlines()
        )
        if q["id"] == report.FOCUS
    )
    additions = [
        p for p in oldp["after"] if report.key(p) not in {report.key(q) for q in oldp["before"]}
    ]
    task = next(t for t in report.previous.eaves.replay_inputs() if t[0]["id"] == report.FOCUS)
    row = task[0]
    g, views, raw, prepared = report.previous.previous.photographic_input(task)
    c = report.previous.previous.trained()[0]
    graph = report.previous.previous.model.apply(raw, prepared, g, c["policy"], c["weights"])
    shell = old.active_outline(graph, Polygon(row["eave"]["ring"], row["eave"]["holes"]), g)
    shape = scale(shell, xfact=g, yfact=g, origin=(0, 0))
    readers = [fit.frame(v) for v in views]
    card, h = fit.registered()
    out = []
    for p in additions:
        seed = np.asarray(p) * g
        opts, x = fit.alternatives(seed, readers, shape)
        if not len(opts) or not np.allclose(opts[0], seed):
            continue
        j, s = fit.choose(opts, x, h)
        # Pure optical overlay: continuous difference between the two surfaces,
        # plus the observed interruption at each end. No survey reaches either fit.
        votes = agreement.evidence(opts, x, s)
        _, k, angle, gap, gain = votes
        chosen = agreement.decide(votes, s, card["improvement"], card.get("agreement"))
        out.append(
            dict(
                original=p,
                learned=(opts[j] / g).tolist(),
                contrast=(opts[k] / g).tolist(),
                scoreGain=float(s[j] - s[0]),
                cut=card["improvement"],
                agreement=dict(degrees=angle, metres=gap, contrast=gain),
                fitAcceptedBeforeTopology=bool(chosen),
                thresholds=card.get("agreement"),
                candidateCount=len(x),
            )
        )
    write(
        WORK / "blind-bearing.json", dict(id=row["id"], image=row["image"]["sha256"], branches=out)
    )


if __name__ == "__main__":
    inspect()

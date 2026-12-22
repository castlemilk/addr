"""Evaluate association and surface separation independently of the edit replay."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_footprint_parts import route
from .replay_footprint_parts import footprint, splits, weights
from .train_footprint_parts import GROUPS, OUT, data, digest, infer, roster, write
from .train_wing_continuity import survey


def decisions(x, t, model, heads):
    a, b, c = [infer(x, h) for h in heads]
    # Score each decision independently. A missing candidate is not a merge.
    on = a >= model["memberFloor"]
    separate = b >= model["splitFloor"]
    associated = separate & (c >= model["attachFloor"])
    neg, primary, other = (t[:, 1] == i for i in range(3))
    rect = (t[:, 2] == 1) & other
    return dict(
        associated=int((associated & other).sum()),
        falseAttachments=int((associated & neg).sum()),
        acceptedSame=int((associated & primary).sum()),
        rectAssociated=int((associated & rect).sum()),
        roofs=len(np.unique(t[:, 0])),
        outside=int(neg.sum()),
        falseMembers=int((on & neg).sum()),
        same=int(primary.sum()),
        falseSplits=int((separate & primary).sum()),
        other=int(other.sum()),
        split=int((separate & other).sum()),
        otherIncluded=int((on & other).sum()),
        includedSeparate=int((on & other & separate).sum()),
        rectangles=int(rect.sum()),
        rectSplit=int((rect & separate).sum()),
        rectIncludedSeparate=int((rect & separate & on).sum()),
        withheld=int((~on & other).sum()),
        sameIncluded=int((on & primary).sum()),
    )


def init(trial):
    global model, heads, auto
    auto = trial
    model, heads = weights()
    cv2.setNumThreads(1)


def intact(s):
    # Start with a complete principal surface. Hide all secondary surfaces from
    # the generator. Neither a supplied panel nor a synthetic step is provided.
    info = survey(s)
    if not info or s["reference"]["policy"] not in ("separate", "intact"):
        return {}
    p, low, rgb, g, _ = info
    z = route(p, [], rgb, np.zeros(2), g, model, heads, infer, trial=auto)
    second = low is not None and low.area * g * g >= 1
    counts = Counter(
        roofs=1, mixed=int(second), proposed=int(bool(z["options"])), drawn=int(bool(z["parts"]))
    )
    counts["secondaryCandidates"] = (
        sum(
            Polygon(opt["part"]).intersection(low).area >= 0.65 * Polygon(opt["part"]).area
            for opt in z["options"]
        )
        if second
        else 0
    )
    if z["parts"]:
        main = Polygon(z["main"])
        full = footprint(main, z["parts"])
        change = full.difference(p)
        truth = p.union(low) if second else p
        counts["falseAddition"] = int(
            change.area > 1.0e-6 and change.intersection(truth).area < 0.65 * change.area
        )
        counts["wrongLevel"] = int(
            second and main.difference(p).intersection(low).area * g * g > 0.15
        )
        counts["recovered"] = int(
            second
            and change.intersection(low).area >= 0.65 * low.area
            and not counts["falseAddition"]
        )
    return counts


def check(trial=False):
    splits()
    ids = {"tile": set(), "photo": set()}
    sources = {}
    for group in GROUPS:
        src = roster(group)
        for k, seen in ids.items():
            keys = {
                s["input"]["tile"] if k == "tile" else s["input"]["image"]["sha256"] for _, s in src
            }
            if seen & keys:
                raise ValueError("Overlapping " + k)
            seen.update(keys)
        if group in GROUPS[2:]:
            sources[group] = src
    result = dict(unconfirmedAttachmentsEnabled=trial, model=digest(OUT / "model.json"), test={})
    m, h = weights()
    strips = Counter()
    search = Counter()
    with ProcessPoolExecutor(4, initializer=init, initargs=(trial,)) as pool:
        for group, src in sources.items():
            counts = Counter()
            for item in pool.map(intact, [s for _, s in src], chunksize=18):
                counts.update(item)
            vals = decisions(*data(group), m, h)
            result["test"][group] = dict(proposals=vals, search=dict(counts))
            strips.update(vals)
            search.update(counts)
            print(group, counts, vals, flush=True)
    result["total"] = dict(proposals=dict(strips), search=dict(search))
    write(OUT / ("attachment-trial.json" if trial else "survey.json"), result)
    print(result["total"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    check(ap.parse_args().trial)

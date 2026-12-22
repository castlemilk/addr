"""Distinguish a missing possible crossing from one rejected by reverse tracing or the final selector."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch

from .. import reciprocal_crest as model
from . import learn_joined_gables as fit
from . import reciprocal_crest_roofs as data

old, cases, OUT = data.old, data.cases, data.OUT


def inspect(job):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    r, marks = job
    im = cases.image(r)
    other = data.earlier.second(r)
    g = r["g"]

    def candidates(pair):
        item = dict(id=pair["peer"], eave=pair["peerEave"], independentRidges=pair["peerLines"])
        return model.base.enumerate_paths(
            im, cases.prior.footprint(pair["sourceEave"]), g, pair["sourceLines"], item, other
        )

    fwd = candidates(r)
    rev = candidates(fit.old_fit.reverse(r))
    pack = model.proposals(fwd, rev)
    vals = model.rates(pack) if pack is not None else None
    card = old.read(OUT / "operating-point.json")["policy"]
    picks = {j for j, _ in model.select(pack, vals, card)} if pack is not None else set()
    refs = cases.reference(r)[0]
    out = []

    def hits(paths, ref):
        a = fit.side_scores(paths[:, 0], ref["source"])[:, 0]
        b = fit.side_scores(paths[:, 1], ref["peer"])[:, 0]
        return np.flatnonzero((a > 0) & (b > 0))

    for m in marks:
        ref = next(v for v in refs if v["mark"] == m)
        forward = hits(fwd.paths, ref) if fwd is not None else []
        reverse = hits(rev.paths[:, ::-1, ::-1], ref) if rev is not None else []
        same = hits(pack.paths, ref) if pack is not None else []
        eligible = []
        best = None
        if len(same):
            threshold = card["gate"] + card["flatPenalty"] * pack.x[same, -1]
            eligible = np.array(same)[
                (vals[same, 0] >= threshold)
                & (vals[same, 1] - card["cost"] * vals[same, 2] >= card["minimum"])
            ]
            best = float(vals[same, 0].max())
        selected = len(set(same) & picks)
        reason = (
            "selected matching route"
            if selected
            else "reciprocal route below final threshold"
            if len(same) and not len(eligible)
            else "alternative won or used an existing source slot"
            if len(same)
            else "no retained two-direction match"
            if len(forward) and len(reverse)
            else "no matching reverse trace"
            if len(forward)
            else "no matching forward trace"
        )
        out.append(
            dict(
                source=r["source"],
                peer=r["peer"],
                mark=m,
                forwardMatches=len(forward),
                reverseMatches=len(reverse),
                reciprocalMatches=len(same),
                aboveNewJoinThreshold=len(eligible),
                selectedTwoSided=selected,
                bestMatchingProbability=best,
                outcome=reason,
            )
        )
    return out


def run():
    markers = {}
    for r in old.read(data.earlier.PARENT / "previous/candidate-decisions.json"):
        if r["outcome"] == "crossing below drawing threshold":
            markers.setdefault((r["source"], r["peer"]), []).append(r["mark"])
    jobs = [
        (r, markers[r["source"], r["peer"]])
        for r in data.records("review")
        if (r["source"], r["peer"]) in markers
    ]
    with ProcessPoolExecutor(3) as pool:
        result = [v for group in pool.map(inspect, jobs, chunksize=2) for v in group]
    if len(result) != 23:
        raise ValueError("Incomplete historic recheck")
    old.corpus.save(OUT / "skipped-decisions.json", result)
    from collections import Counter

    print(Counter(v["outcome"] for v in result), flush=True)


if __name__ == "__main__":
    run()

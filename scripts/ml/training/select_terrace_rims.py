"""Choose an operating point exclusively on calibration regions before freezing the new roofs."""

import os

import numpy as np

from .. import roof_terrace_rims as model
from . import terrace_rim_selector as learning
from . import terrace_rim_trial as trial
from .calibrate_terrace_rims import shortlisted
from .small_eave_returns import digest, write


def calibrate():
    rows = learning.dataset("calibration")
    edits = dict(np.load(trial.WORK / "candidate-100.npz"))
    edits.update(dict(np.load(trial.WORK / "selector.npz")))
    weights = model.combine_weights(edits, model.parent.registered()[1])
    candidates = []
    low = np.array([r["form"][0] for r in rows])
    simple = np.array([bool(r["plane"]) for r in rows])
    pitched = np.array([r["family"] == "pitched" and not len(r["ref"]) for r in rows])
    tiles = np.array([r["tile"].item() for r in rows])
    for mode in ("native", "field", "joint", "joint-native", "corroborated"):
        scores = [model.evidence_scores(r["x"], int(r["nativeWidth"]), weights, mode) for r in rows]
        for band in (0.75, 1.0):
            summaries = [shortlisted(r, s, band) for r, s in zip(rows, scores, strict=True)]
            ranks = np.full((len(rows), 14), -1.0)
            gain = np.zeros((len(rows), 15), int)
            for i, (s, n) in enumerate(summaries):
                ranks[i, : len(s)] = s
                gain[i, : len(n)] = n
            best = None
            for cut in np.arange(0.36, 0.951, 0.02).round(2):
                proposal_count = (ranks >= cut).sum(1)
                for low_cut in (0.26, 0.45, 0.63, 0.74):
                    n = np.where(low >= low_cut, proposal_count, 0)
                    for cap in (2, 4, 8, 14):
                        k = np.minimum(n, cap)
                        hits = gain[np.arange(len(rows)), k]
                        tp = int(hits.sum())
                        extra = int(k.sum() - tp)
                        regions = len(set(tiles[hits > 0]))
                        if k[simple | pitched].any() or regions < 2 or tp <= extra:
                            continue
                        key = (tp - 1.5 * extra, tp, -extra, regions, float(cut), low_cut, -cap)
                        candidate = dict(
                            mode=mode,
                            band=band,
                            cut=float(cut),
                            low=low_cut,
                            cap=cap,
                            correct=tp,
                            false=extra,
                            regions=regions,
                            objective=key[0],
                        )
                        if best is None or key > best[0]:
                            best = key, candidate
            if best:
                candidates.append(best[1])
                print(best[1], flush=True)
    rule = max(candidates, key=lambda c: (c["objective"], c["correct"], -c["false"]))
    write(
        trial.WORK / "policy.json",
        dict(
            chosen=rule,
            comparisons=candidates,
            calibrationRoofs=1594,
            eligible=len(rows),
            fitSha256=digest(trial.WORK / "field-fit.json"),
            parentWeights=model.parent.registered()[0]["weightsSha256"],
        ),
    )
    np.savez_compressed(trial.WORK / "weights.npz", **edits)
    print("locked", rule, flush=True)


if __name__ == "__main__":
    calibrate()
    os._exit(0)

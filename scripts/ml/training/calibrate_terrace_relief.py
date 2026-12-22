"""Calibrate registered height steps by construction geometry on validation roofs only."""

from functools import lru_cache

import numpy as np

from .. import roof_local_terraces as model
from .. import roof_terrace_relief as relief
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .fit_terrace_relief import load
from .local_terrace_trial import WORK
from .small_eave_returns import digest, read, write


def run():
    rows = load("validation")
    pack = dict(np.load(WORK / "relief-weights.npz"))
    for r in rows:
        r["sc"], r["lo"] = relief.scores(r["x"], pack) if len(r["x"]) else ([], [])
    report = []
    cuts = np.full(4, 1.01)
    for sources, min_precision in (([1, 2], 0.89), ([0, 3], 0.90)):
        subsets = []
        for r in rows:
            which = np.isin(r["s"], sources)
            if not which.any():
                continue
            v, f, p = r["sc"][which], r["lo"][which], r["p"][which]
            ref = r["ref"].tolist()
            subsets.append(
                (
                    v,
                    f,
                    p,
                    str(r["family"]),
                    lru_cache(None)(
                        lambda idx, p=p, ref=ref: len(line_match_pairs(ref, p[list(idx)].tolist()))
                    ),
                )
            )
        sweep = []
        for cutoff in np.arange(0.35, 0.981, 0.025):
            correct, extra, sites, pitched_false = 0, 0, 0, 0
            for v, f, p, family, count in subsets:
                ind = np.flatnonzero((v >= cutoff) & (f >= 0.5))
                if not len(ind):
                    continue
                keep = model.select(p[ind], np.zeros(len(ind), int), v[ind], f[ind], [cutoff], 1)
                n = count(tuple(ind[keep]))
                correct += n
                extra += len(keep) - n
                sites += n > 0
                pitched_false += len(keep) - n if family == "pitched" else 0
            sweep.append(
                dict(
                    cut=round(float(cutoff), 3),
                    matched=correct,
                    false=extra,
                    roofs=sites,
                    pitchedFalse=pitched_false,
                )
            )
        allowed = [
            q
            for q in sweep
            if q["roofs"] >= 5
            and q["matched"] / (q["false"] + q["matched"]) >= min_precision
            and q["pitchedFalse"] <= 3
        ]
        best = (
            max(allowed, key=lambda e: (e["matched"] - e["false"], -e["false"], e["cut"]))
            if allowed
            else None
        )
        cuts[sources] = best["cut"] if best else 1.01
        report.append(dict(sources=sources, minimum=min_precision, selected=best, sweep=sweep))
        print(sources, best, flush=True)
    rgb = read(WORK / "candidate-card.json")
    params = dict(np.load(WORK / "local-weights.npz"))
    params.update(pack)
    params.update(dict(np.load(WORK / "platform-weights.npz")))
    extent = read(WORK / "extent-fit.json")
    agreement_span = read(WORK / "span-agreement.json")
    if extent["selected"] or agreement_span["selected"]:
        params.update(dict(np.load(WORK / "extent-weights.npz")))
    np.savez_compressed(model.WEIGHTS, **params)
    card = dict(
        rgb,
        weightsSha256=digest(model.WEIGHTS),
        laserCuts=cuts.tolist(),
        laserFit=read(WORK / "relief-fit.json"),
        laserCalibration=report,
    )
    agreement = read(WORK / "agreement.json")
    platform = read(WORK / "platform-fit.json")
    card.update(
        agreementCut=(agreement["selected"] or {"cut": 1.01})["cut"],
        platformCut=(platform["selected"] or {"cut": 1.01})["cut"],
        planeAgreement=agreement["selected"],
        platformFit=platform,
        extentCut=(extent["selected"] or {"cut": 1.01})["cut"],
        extentFit=extent,
        spanAgreementCut=(agreement_span["selected"] or {"cut": 1.01})["cut"],
        spanAgreement=agreement_span["selected"],
    )
    write(model.CARD, card)


if __name__ == "__main__":
    run()

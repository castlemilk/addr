"""Choose local drawing thresholds on independent calibration buildings, then seal the weights."""

from functools import lru_cache

import numpy as np

from .. import roof_local_terraces as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .fit_local_terraces import load_rows
from .local_terrace_trial import WORK
from .small_eave_returns import digest, read, write


def calibrate():
    rows = load_rows("validation")
    pack = dict(np.load(WORK / "local-weights.npz"))
    for r in rows:
        r["scores"], r["flats"] = model.scores(r["x"], pack) if len(r["x"]) else ([], [])
    # One-to-one precision on actual selected lines, including duplicate and short-span penalties.
    # Fit separately for finite optical lines, boundaries from the eave, and four-corner platforms.
    cuts, detail = [], []
    for category, minimum in enumerate((0.90, 0.85, 0.85)):
        options = []
        subsets = []
        for r in rows:
            sel = r["s"] == category
            if not sel.any():
                continue
            p, v, f = r["p"][sel], r["scores"][sel], r["flats"][sel]
            refs = r["ref"].tolist()
            subsets.append(
                (
                    p,
                    v,
                    f,
                    r["family"],
                    lru_cache(None)(
                        lambda indices, p=p, refs=refs: len(
                            line_match_pairs(refs, p[list(indices)].tolist())
                        )
                    ),
                )
            )
        for cut in np.arange(0.30, 0.981, 0.025):
            correct, false, sites, pitched_false = 0, 0, 0, 0
            for p, v, f, family, count in subsets:
                idx = (v >= cut) & (f >= 0.5)
                if not idx.any():
                    continue
                ii = np.flatnonzero(idx)
                selected = model.select(
                    p[idx], np.zeros(len(ii), dtype=int), v[idx], f[idx], [cut], 1
                )
                matched = count(tuple(ii[selected]))
                correct += matched
                false += len(selected) - matched
                pitched_false += (len(selected) - matched) if family == "pitched" else 0
                sites += matched > 0
            options.append(
                dict(
                    cut=round(float(cut), 3),
                    matched=correct,
                    false=false,
                    roofs=sites,
                    pitchedFalse=pitched_false,
                )
            )
        eligible = [
            e
            for e in options
            if e["roofs"] >= 3
            and e["matched"] / (e["matched"] + e["false"]) >= minimum
            and e["pitchedFalse"] <= 2
        ]
        best = (
            max(eligible, key=lambda e: (e["matched"] - e["false"], -e["false"], e["cut"]))
            if eligible
            else None
        )
        cuts.append(best["cut"] if best else 1.01)
        detail.append(dict(category=category, minimum=minimum, selected=best, sweep=options))
        print(category, best, flush=True)
    info = read(WORK / "fit.json")
    card = dict(
        version=model.VERSION,
        weightsSha256=digest(WORK / "local-weights.npz"),
        cuts=cuts,
        calibration=detail,
        training={
            k: {key: v for key, v in values.items() if key != "ids"} for k, values in info.items()
        },
    )
    write(WORK / "candidate-card.json", card)


if __name__ == "__main__":
    calibrate()

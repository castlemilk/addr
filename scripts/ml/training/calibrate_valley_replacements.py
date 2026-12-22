"""Choose support for exchanging one automatic valley placement on separate calibration roofs."""

from pathlib import Path

import numpy as np

from .. import pitch_junction_evidence as evidence
from .. import valley_span_replacement as swap
from . import bench_pitch_junctions as trial
from . import bench_roof_line_field as bench
from . import verify_pitch_junctions as verify
from .pitch_junction_data import OUT, WORK
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure


def calibrate():
    group = "calibrate"
    data = read(WORK / "calibrate-evidence.json")
    from . import fit_wing_valley_spans as wing

    branches = dict(bench.parallel(wing.sample, bench.jobs([group])))
    thresholds = [0.64, 0.76, 0.84, 0.89, 0.92, 0.945, 0.96, 0.975, 0.99, 1.000001]
    margins = [0.04, 0.15, 0.3, 0.5, 0.7]
    totals = np.zeros((len(thresholds), len(margins), 5))
    card = read(evidence.CARD)
    for _, r in bench.jobs([group]):
        uid, g = r["id"], r["g"]
        c = data[uid]
        pool = [q for q in c["ranked"] if "incumbent" not in q] + branches[uid]
        kept, added, _ = evidence.complete(
            c["core"], c["wide"], c["ranked"], branches[uid], g, card, review=False
        )
        prior = c["core"] + kept + added
        ref = bench.truth(r, verify.answers(group)[uid])["valley"]
        before = measure(ref, trial.metric_lines(prior, "valley", g))
        initial = set(before["matches"])
        options = swap.alternatives(prior, pool, g)
        cache = {}
        for i, t in enumerate(thresholds):
            for j, m in enumerate(margins):
                keys = tuple(
                    o["index"] for o in options if o["candidate"]["score"] >= t and o["margin"] >= m
                )
                if not keys:
                    continue
                if keys not in cache:
                    pred = swap.apply(prior, options, g, t, m)
                    score = measure(ref, trial.metric_lines(pred, "valley", g))
                    found = set(score["matches"])
                    cache[keys] = np.array(
                        [
                            len(found) - len(initial),
                            len(initial - found),
                            score["coveredM"] - before["coveredM"],
                            len(score["whole"]) - len(before["whole"]),
                            sum(item is not old for item, old in zip(pred, prior, strict=True)),
                        ]
                    )
                totals[i, j] += cache[keys]
    gain, lost, metres, whole, changed = totals.transpose(2, 0, 1)
    valid = (gain >= 0) & (metres >= 0) & (whole >= 0) & (lost <= 1 + gain * 0.35)
    utility = np.where(valid, 6 * gain + metres + whole - 3 * lost - 0.08 * changed, -1e6)
    best = np.unravel_index(utility.argmax(), utility.shape)
    best = max(zip(*np.where(utility == utility[best]), strict=True), key=lambda q: (q[0], q[1]))
    policy = dict(threshold=thresholds[best[0]], margin=margins[best[1]])
    write(
        OUT / "replacement-calibration.json",
        dict(
            roofs=len(data),
            thresholds=thresholds,
            margins=margins,
            grid=totals.round(4).tolist(),
            policy=policy,
            selected=totals[best].round(3).tolist(),
        ),
    )
    card.update(
        engine=digest(Path(evidence.__file__)),
        replacement=policy,
        replacementEngine=digest(Path(swap.__file__)),
        replacementCalibration=digest(OUT / "replacement-calibration.json"),
    )
    write(evidence.CARD, card)
    print(policy, totals[best], flush=True)


if __name__ == "__main__":
    calibrate()

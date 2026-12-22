"""Choose valley decisions on separate calibration roofs with independent checks of extra lines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import cv2
import numpy as np

from .. import roof_seam_valleys as model
from ..scene_training import atomic_json
from . import train_seam_valley_pairs as paired
from . import train_seam_valleys as train

cases = train.cases
cal = cases.first.cal
CALIBRATION = cases.panel.WORK / "calibration.json"


@cache
def weights(path=train.WEIGHTS):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files if k != "features"}


def policies(tier):
    return [
        dict(
            add=a,
            move=m,
            margin=0.075,
            pair=p,
            veto=v,
            joined=join,
            limit=4 if tier == "automatic" else 6,
        )
        for a, m, p, v, join in product(
            (0.46, 0.60, 0.72, 0.83, 0.91, 0.965, 1.04),
            (0.35, 0.65, 1.04),
            (0.50, 0.72, 0.90, 0.96, 1.04),
            (0, 0.07),
            (True, False),
        )
    ]


def evaluate(job):
    cv2.setNumThreads(1)
    grid = {k: policies(k) for k in cases.TIERS}
    sums = {k: np.zeros((len(v), len(cal.METRICS))) for k, v in grid.items()}
    records = {row["uid"]: (row, pool) for row, pool, _ in train.records("validation", job)}
    for uid, _, _, _, _, judge in cases.fit.old.cases(job):
        if uid not in records:
            continue
        row, pool = records[uid]
        rank = model.Ranked(
            pool, model.score_bundle(pool, weights()), row["g"], weights(paired.WEIGHTS)
        )
        measure = cal.drawing_scorer(row["refs"], row["g"], judge)
        for tier, options in grid.items():
            original = row["base"][tier]
            before = measure(original["lines"])
            for i, rules in enumerate(options):
                chosen = rank.choose(original, rules)
                if chosen["seamValleyEdits"]:
                    sums[tier][i] += measure(chosen["lines"]) - before
    print(job[0], len(records), flush=True)
    return cases.data.region(job), list(records), sums


def fit(workers):
    areas = sorted(cases.fit.old.jobs("validation"))
    totals = {
        c: {t: np.zeros((len(policies(t)), len(cal.METRICS))) for t in cases.TIERS}
        for c in cal.CITIES
    }
    roster = []
    with ProcessPoolExecutor(workers) as pool:
        for city, uids, sums in pool.map(evaluate, areas):
            roster.extend([city, uid] for uid in uids)
            for t in cases.TIERS:
                totals[city][t] += sums[t]
    trial = {}
    winners = {}
    for t in cases.TIERS:
        grid = policies(t)
        trial[t] = [
            dict(
                policy=p,
                areas={
                    c: dict(zip(cal.METRICS, totals[c][t][i].tolist(), strict=True)) for c in totals
                },
            )
            for i, p in enumerate(grid)
        ]
        choices = []
        for result in trial[t]:
            rc = list(result["areas"].values())
            # A new rule must retain length and recall in each region. Automatic output
            # also needs a non-increasing confirmed error count across the calibration set.
            if any(v["missed"] > 0 or v["coverageM"] < -0.01 for v in rc):
                continue
            misses, false, covered, double = (
                sum(v[m] for v in rc) for m in ("missed", "false", "coverageM", "duplicates")
            )
            # Partial surveys cannot confirm every extra. Cap growth of the unverified
            # queue independently of confirmed false positives in complete Swiss labels.
            unresolved = sum(v["unresolved"] for v in rc)
            if t == "automatic" and (
                any(v["false"] > 0 for v in rc) or unresolved > 2 * -misses + 4
            ):
                continue
            if t == "review" and unresolved > 5 * -misses + 10:
                continue
            other = sum(v["supportedOther"] for v in rc)
            if other - misses < 0:
                continue
            if double > 0 or false > (0 if t == "automatic" else -misses / 3):
                continue
            p = result["policy"]
            choices.append(
                (
                    (
                        -misses,
                        -false,
                        covered,
                        other,
                        -unresolved,
                        -p["add"],
                        p["move"],
                        -p["veto"],
                    ),
                    result,
                )
            )
        if not choices:
            raise ValueError("Identity rule failed calibration")
        winners[t] = max(choices, key=lambda pair: pair[0])[1]
    atomic_json(
        CALIBRATION,
        dict(
            validationIds=roster,
            areas=areas,
            policy={t: k["policy"] for t, k in winners.items()},
            selected=winners,
            grid=trial,
            selector=cases.digest(model.__file__),
            weights=cases.digest(train.WEIGHTS),
            pairWeights=cases.digest(paired.WEIGHTS),
        ),
    )
    print(winners, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=10)
    fit(cli.parse_args().workers)

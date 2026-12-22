"""Check independent endpoint votes on separate development roofs, preserving real roof stops."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from . import select_ridge_gable_stop as seed

w, c, d, old, pick = seed.wing, seed.core, seed.d, seed.old, seed.pick
THRESHOLDS = [0.32, 0.40, 0.47, 0.53, 0.59, 0.65, 0.71, 0.77, 0.83, 0.89, 0.95, 1.1]


def parameters(roofs):
    grid = np.array(list(product(THRESHOLDS, repeat=3)))
    total = np.zeros((len(grid), 3, 9))
    for roof in roofs:
        for ix, (_slot, _end, mode, z, s, j, r, _, _, truth) in enumerate(roof["samples"]):
            origin, value = w.decide(z, s, c.policy(), j, r, w.policy())
            if origin:
                continue
            arms = w.at_true_wall(w.corroboration(z, s, j, r), roof["walls"][ix])
            if not arms:
                continue
            margins = np.array([conf - grid[:, a] for a, _, conf in arms])
            selected = np.where(
                margins.max(0) >= 0, np.array([k for _, k, _ in arms])[margins.argmax(0)], 0
            )
            total[:, 0 if mode == "native" else 2 if mode == "actual-stop" else 1] += (
                pick.statistics(z, truth)[selected]
            )

    def utility(x):
        return x @ np.array([5.0, -7.0, -13.0, -6.0, -2.0, -0.95, 0.63, 0.28, 0])

    candidates = []
    for rule, delta in zip(grid, total, strict=True):
        n, cut, stop = delta
        score = utility(n) + 0.38 * utility(cut) + 0.85 * utility(stop)
        if n[2] or n[3] or stop[2]:
            score -= 2000 * (n[2] + n[3] + stop[2])
        candidates.append((float(score), rule.tolist(), delta))
    candidates.sort(key=lambda q: -q[0])
    distinct = {}
    for score, rule, delta in candidates:
        k = tuple(np.round(delta.flatten(), 3))
        distinct.setdefault(k, (score, rule, delta))
    ordered = list(distinct.values())
    limited = ordered[:55]
    for fail in (0, 1, 2):
        limited.extend(
            [
                q
                for q in ordered
                if q[2][0, 1] <= fail and q[2][0, 2] == 0 and q[2][0, 3] == 0 and q[2][2, 2] == 0
            ][:25]
        )
    for channel in (0, 1, 2):
        others = [i for i in (0, 1, 2) if i != channel]
        limited.extend(q for q in candidates if min(q[1][i] for i in others) > 1)
    return list({tuple(q[1]): q for q in limited}.values())


def assess(pack):
    roof, b, marks, thresholds = pack
    lines = b["lines"]
    g = roof["g"]
    init, initial = pick.actual(marks, lines, g)
    opts = []
    for sample_id, (slot, end, mode, z, s, j, r, _, _, _) in enumerate(roof["samples"]):
        if mode != "native":
            continue
        ix, vals = w.decide(z, s, c.policy(), j, r, w.policy())
        arms = [] if ix else w.at_true_wall(w.corroboration(z, s, j, r), roof["walls"][sample_id])
        if ix or arms:
            opts.append((slot, end, z, s, ix, vals, arms))
    memo = {}
    out = []
    for limits in thresholds:
        proposed = []
        for slot, end, z, s, ix, val, arms in opts:
            ix, val, _ = w.corroborated(ix, val, arms, limits)
            if ix:
                proposed.append((val[ix] - val[0], slot, end, z, s, ix))
        new, changes = c.render_moves(lines, g, proposed)
        key = tuple(sorted((m["inputToParentSlot"], m["end"], *m["tip"]) for m in changes))
        if key not in memo:
            if not key:
                memo[key] = np.zeros(10)
            else:
                v, ends = pick.actual(marks, new, g)
                common = initial.keys() & ends.keys()
                over = sum(int(((initial[k] <= 0.5) & (ends[k] > 0.5)).sum()) for k in common)
                worse = sum(
                    int(((ends[k] > 0.5) & (ends[k] > initial[k] + 0.25)).sum()) for k in common
                )
                memo[key] = np.r_[
                    v - init, over, worse, len(initial.keys() - ends.keys()), len(changes)
                ]
        out.append(memo[key])
    return np.stack(out)


def main():
    roofs = seed.sample_data()
    obs = {r["id"]: r["samples"] for r in old.corpus.records(d.WORK / "dev-wall.jsonl")}
    for rr in roofs:
        rr["walls"] = [
            w.wall.ratings(np.array(x)) if x is not None else None for x in obs.pop(rr["id"])
        ]
        if len(rr["walls"]) != len(rr["samples"]):
            raise ValueError("Roof-wall observations out of order")
    if obs:
        raise ValueError("Unregistered roof-wall observations")
    pool = parameters(roofs)
    targets = [q[1] for q in pool]
    baselines = {r["id"]: (b, marks) for _, r, b, marks in pick.fit.training_jobs("dev")}
    with ProcessPoolExecutor(5) as workers:
        values = np.stack(
            list(
                workers.map(assess, [(r, *baselines[r["id"]], targets) for r in roofs], chunksize=4)
            )
        ).sum(0)
    choices = []
    for (u, rule, stats), v in zip(pool, values, strict=True):
        hit, fp, full, tight, cov, extra, over, worse, lost, edits = v
        score = (
            5 * hit
            - 4 * fp
            + 1.5 * full
            + 2 * tight
            + 0.85 * cov
            - 1.1 * extra
            - 15 * over
            - 6 * worse
            - 6 * lost
            + 0.30 * u
        )
        if hit < 0 or fp > 0 or over or worse or lost or cov < -0.1 or extra > max(1.0, 0.86 * cov):
            score -= 10000
        choices.append(
            dict(
                rule=rule,
                score=float(score),
                natural=stats[0].tolist(),
                cut=stats[1].tolist(),
                realStops=stats[2].tolist(),
                drawnDelta=v.tolist(),
            )
        )
    best = max(choices, key=lambda x: x["score"])
    old.corpus.save(
        w.OUT / "agreement.json",
        dict(
            thresholds=best["rule"],
            wall=seed.sha(w.OUT / "wall.json"),
            chosen=best,
            program=seed.sha(Path(__file__)),
            prior=seed.sha(w.OUT / "selection.json"),
            geometry=w.feature_signature(),
            development=seed.sha(d.WORK / "dev-wing-features.jsonl"),
            trials=len(roofs),
            alternatives=choices,
        ),
    )
    print("Selected", best, flush=True)


if __name__ == "__main__":
    main()

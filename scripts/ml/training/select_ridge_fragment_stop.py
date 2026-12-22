"""Select the final finite-tip rule using separate observed roofs and protected-stop controls."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import calibrate_stop_agreement as multi

w, c, pick, old, d = multi.w, multi.c, multi.pick, multi.old, multi.d
frag = w.fragments
cuts = np.r_[np.arange(0.27, 0.91, 0.025), 1.1]


def collect(job):
    rr, b, marks, observed, wall_data = job
    lines = b["lines"]
    g = rr["g"]
    init, original = pick.actual(marks, lines, g)
    proposed = [[] for _ in cuts]
    side = np.zeros((len(cuts), 3, 9))
    for sample, raw, wall in zip(rr["samples"], observed, wall_data, strict=True):
        slot, end, mode, z, s, j, r, _, _, truth = sample
        witness = None if wall is None else w.wall.ratings(np.array(wall))
        ix, val = w.decide(z, s, c.policy(), j, r, w.policy())
        votes = w.at_true_wall(w.corroboration(z, s, j, r), witness)
        ix, val, cert = w.corroborated(ix, val, votes, w.agreement_policy())
        observations = [(i, np.array(x)) for i, x in raw]
        opts = frag.proposals(z, s, observations, witness) if not ix else []
        stats = pick.statistics(z, truth)
        for k, cut in enumerate(cuts):
            i, v, proof = w.choose_final(z, s, ix, val, cert, r, witness, opts, cut)
            side[k, 0 if mode == "native" else 2 if mode == "actual-stop" else 1] += stats[i]
            if mode == "native" and i:
                proposed[k].append((v[i] - v[0], slot, end, z, s, i))
    out = []
    memo = {}
    for p in proposed:
        new, changes = c.render_moves(lines, g, p)
        key = tuple(sorted((m["inputToParentSlot"], m["end"], *m["tip"]) for m in changes))
        if key not in memo:
            if not key:
                memo[key] = np.zeros(10)
            else:
                v, ends = pick.actual(marks, new, g)
                common = original.keys() & ends.keys()
                over = sum(int(((original[k] <= 0.5) & (ends[k] > 0.5)).sum()) for k in common)
                worse = sum(
                    int(((ends[k] > 0.5) & (ends[k] > original[k] + 0.25)).sum()) for k in common
                )
                memo[key] = np.r_[
                    v - init, over, worse, len(original.keys() - ends.keys()), len(changes)
                ]
        out.append(memo[key])
    return np.stack(out), side


def main():
    roofs = multi.seed.sample_data()

    def ids(k):
        return {r["id"]: r["samples"] for r in old.corpus.records(d.WORK / (k + ".jsonl"))}

    walls = ids("dev-wall")
    obs = ids("dev-fragments")
    cases = {r["id"]: (b, marks) for _, r, b, marks in pick.fit.training_jobs("dev")}
    with ProcessPoolExecutor(6) as workers:
        rr = list(
            workers.map(
                collect,
                [(r, *cases[r["id"]], obs[r["id"]], walls[r["id"]]) for r in roofs],
                chunksize=3,
            )
        )
    result = np.stack([a for a, _ in rr]).sum(0)
    ends = np.stack([a for _, a in rr]).sum(0)
    pool = []
    for cut, v, delta in zip(cuts, result, ends, strict=True):
        hit, fp, full, tight, cov, extra, over, worse, lost, n = v
        native, short, proper = delta

        def utility(x):
            return x @ np.array([4.0, -7.0, -12.0, -5.0, -1.7, -0.9, 0.62, 0.25, 0.0])

        score = (
            5.5 * hit
            - 4 * fp
            + 1.5 * full
            + 2 * tight
            + 0.88 * cov
            - 1.03 * extra
            - 14 * over
            - 6 * worse
            - 6 * lost
            + 0.42 * utility(native)
            + 0.13 * utility(short)
            + 0.55 * utility(proper)
        )
        if (
            over
            or worse
            or lost
            or fp > 0
            or hit < 0
            or native[2]
            or proper[2]
            or cov < -0.03
            or extra > max(1.0, 0.92 * cov)
        ):
            score -= 10000
        pool.append(
            dict(
                threshold=float(cut),
                score=float(score),
                drawnDelta=v.tolist(),
                natural=native.tolist(),
                short=short.tolist(),
                realStops=proper.tolist(),
            )
        )
    best = max(pool, key=lambda q: q["score"])
    old.corpus.save(
        frag.OUT / "fragment-selection.json",
        dict(
            threshold=best["threshold"],
            chosen=best,
            prior=multi.seed.sha(w.OUT / "agreement.json"),
            weights=multi.seed.sha(frag.OUT / "fragments.json"),
            program=multi.seed.sha(Path(__file__)),
            roofs=len(roofs),
            alternatives=pool,
        ),
    )
    print("Selected", best, flush=True)


if __name__ == "__main__":
    main()

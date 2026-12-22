"""Choose when to extend one of two parallel crest traces using separate development roofs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import ridge_axis_owner as owner
from .. import ridge_gable_stop as wing
from . import select_ridge_stop_choice as pick

d, core, old = pick.d, pick.m, pick.old
cuts = np.r_[-1.0, np.arange(-0.20, 0.96, 0.035)]


def measure(job):
    _, row, b, marks = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    initial = b["lines"]
    _, moves, _ = wing.refine(
        im,
        shell,
        g,
        b["upstream"],
        (initial, b["edits"], b["mapping"]),
        apply_ownership=False,
        preserve_bearing=False,
    )
    if not moves:
        return np.zeros((len(cuts), 15))
    data = owner.evidence(initial, core.parent.Frame(im, shell, g))
    base, initial_ends = pick.actual(marks, initial, g)
    dist = {}
    for q in moves:
        slot, side = q["inputToParentSlot"], q["end"]
        path = core.parent.geom.base.path(initial[slot]) * g
        ref = pick.fit.previous.reference(path, marks, g)
        e = None
        if ref is not None:
            u = core.parent.unit(ref[side] - ref[1 - side])
            pt = np.asarray(q["tip"]) * g
            before = (path[side] - ref[side]) @ u
            after = (pt - ref[side]) @ u
            e = (
                np.linalg.norm(pt - ref[side]) <= 0.5 < np.linalg.norm(path[side] - ref[side]),
                before <= 0.5 < after,
                after > 0.5 and after > before + 0.25,
            )
        dist[slot, side] = (np.linalg.norm(path[1] - path[0]), e)
    out = []
    memo = {}
    for cut in cuts:
        kept = [
            q
            for q in moves
            if owner.keep(
                data,
                q["inputToParentSlot"],
                q["advanceM"],
                dist[q["inputToParentSlot"], q["end"]][0],
                cut,
            )
        ]
        key = tuple((q["inputToParentSlot"], q["end"]) for q in kept)
        if key not in memo:
            if not kept:
                memo[key] = np.zeros(15)
            else:
                lines = list(initial)
                wins = over = signed = 0
                wrong = right = 0.0
                for q in kept:
                    slot, side = q["inputToParentSlot"], q["end"]
                    p = list(lines[slot]["points"])
                    p[side] = q["tip"]
                    lines[slot] = dict(lines[slot], points=p)
                    info = dist[slot, side][1]
                    if info is None:
                        wrong += q["advanceM"]
                    else:
                        won, excess, worse = info
                        wins += won
                        over += excess
                        signed += worse
                        right += q["advanceM"]
                v, ends = pick.actual(marks, lines, g)
                common = initial_ends.keys() & ends.keys()
                past = sum(int(((initial_ends[k] <= 0.5) & (ends[k] > 0.5)).sum()) for k in common)
                worsened = sum(
                    int(((ends[k] > 0.5) & (ends[k] > initial_ends[k] + 0.25)).sum())
                    for k in common
                )
                memo[key] = np.r_[
                    v - base,
                    past,
                    worsened,
                    len(initial_ends.keys() - ends.keys()),
                    len(kept),
                    wins,
                    over,
                    signed,
                    right,
                    wrong,
                ]
        out.append(memo[key])
    return np.stack(out)


def main():
    jobs = pick.fit.training_jobs("dev")
    with ProcessPoolExecutor(7) as workers:
        result = np.stack(list(workers.map(measure, jobs, chunksize=2))).sum(0)
    pool = []
    for cut, v in zip(cuts, result, strict=True):
        (
            hits,
            fp,
            full,
            tight,
            cov,
            extra,
            over,
            worse,
            lost,
            moves,
            wins,
            individual_over,
            individual_worse,
            good_len,
            false_len,
        ) = v
        # Credit an independently matched ridge and invoice unsupported length in
        # full, including long strokes that never matched a surveyed crest.
        score = (
            7 * hits
            - 5 * fp
            + 1.2 * full
            + 1.8 * tight
            + 1.3 * cov
            - 1.75 * extra
            + 1.7 * wins
            - 0.48 * false_len
        )
        if (
            over
            or worse
            or individual_over
            or individual_worse
            or lost
            or hits < 0
            or fp > 0
            or cov < 0
        ):
            score -= 10000
        pool.append(dict(cut=float(cut), score=float(score), metrics=v.tolist()))
    best = max(pool, key=lambda q: q["score"])
    sha = core.parent.whole.sha
    old.corpus.save(
        owner.OUT / "owner-choice.json",
        dict(
            threshold=best["cut"],
            chosen=best,
            program=sha(Path(__file__)),
            weights=sha(owner.OUT / "owner.json"),
            upstream=sha(owner.OUT / "hip-junctions.json"),
            source=sha(d.WORK / "dev-baseline.jsonl"),
            roofs=len(jobs),
            alternatives=pool,
        ),
    )
    print(best, flush=True)


if __name__ == "__main__":
    main()

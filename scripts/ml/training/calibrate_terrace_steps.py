"""Calibrate terrace edges on different buildings, including repeat observations of the same line."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_terrace_steps as steps
from ..roof_terrace_evidence import RoofImage
from . import terrace_samples as data
from .small_eave_returns import read, shell, write
from .terrace_step_reference import aligned_labels, surveyed_steps


def samples(job):
    split, tile = job
    cv2.setNumThreads(1)
    with np.load(data.WORK / "step-weights.npz", allow_pickle=False) as f:
        weights = dict(f)
    folder = data.WORK / split / tile
    answers = read(folder / "answers.json")
    bank = []
    for row in read(folder / "inputs.json"):
        g, roof, uid = row["g"], shell(row), row["id"]
        ans = answers[uid]
        tri = np.asarray(ans["mesh"])
        if data.surface_label(tri)[0] != "low":
            continue
        gold = surveyed_steps(tri, ans["pixelOrigin"], g)
        im, others = data.bank.aerial.photographs(folder, row)
        readers = [RoofImage(pic, roof, g) for pic in [im, *others]]
        for group, use in [("single", readers[:1])] + ([("paired", readers)] if others else []):
            paths, votes, short = steps.measurements(use, roof, g, weights)
            if not len(paths):
                continue
            scores = steps.rank_scores(votes)
            yes = aligned_labels(paths, gold, g)
            # Each physical boundary counts once even if two close raw segments proposed it.
            accepted = []
            lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
            for i in np.argsort(scores + 0.05 * np.log1p(lengths))[::-1]:
                if scores[i] < 0.25 or not steps.distinct(paths[i], accepted, g):
                    continue
                accepted.append(paths[i])
                bank.append([group, bool(short[i]), float(scores[i]), int(yes[i]), uid, split])
    return bank


def calibrate():
    jobs = [(s, t) for s in ("validation", "stepvalidation") for t in data.CALIBRATE]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for part in pool.map(samples, jobs) for r in part]
    out = {}

    def fit(group, short):
        subset = [r for r in rows if r[0] == group and (short is None or r[1] == short)]
        for threshold in np.arange(0.42, 0.991, 0.01):
            selected = [r for r in subset if r[2] >= threshold]
            ordinary = [r[3] for r in selected if r[5] == "validation"]
            if (
                len(selected) >= 5
                and np.mean([r[3] for r in selected]) >= 0.82
                and (not ordinary or np.mean(ordinary) >= 0.70)
            ):
                return float(round(threshold, 2)), [sum(r[3] for r in selected), len(selected)]
        return None, []

    for group in ("single", "paired"):
        general, stats = fit(group, None)
        cutoff = general if general is not None else 1.001
        out[group] = {}
        for short, name in ((True, "return"), (False, "other")):
            cut, stats_local = fit(group, short)
            out[group][name] = cut if cut is not None else cutoff
            out[group][name + "Validation"] = stats_local if cut is not None else stats
    write(data.WORK / "step-calibration.json", dict(policy=out, roofs=len({r[4] for r in rows})))
    print(out, flush=True)


if __name__ == "__main__":
    calibrate()

"""Learn to select both crest stops from unaltered aerials on separate training roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import merged_crest as model
from . import learn_natural_crest as prior
from . import merged_crest_roofs as dataset

old, OUT, WORK = dataset.old, dataset.OUT, dataset.WORK


def reference(seed, marks, g):
    # Both endpoints must come from a single independently surveyed crest.
    best = None
    rating = -np.inf
    size = np.linalg.norm(seed[1] - seed[0])
    u = model.unit(seed[1] - seed[0])
    n = model.geom.normal(u)
    for m in marks:
        p = model.geom.base.path(m) * g
        if len(p) != 2:
            continue
        v = model.unit(p[1] - p[0])
        angle = u @ v
        if abs(angle) < 0.971:
            continue
        if angle < 0:
            p = p[::-1]
        st = (p - seed[0]) @ u
        sep = abs((p - seed[0]) @ n)
        overlap = max(0.0, min(size, st[1]) - max(0, st[0]))
        length = np.linalg.norm(p[1] - p[0])
        if sep.mean() > 0.55 or overlap < 0.49 * min(size, length):
            continue
        value = overlap / max(size, length) - 0.48 * sep.mean()
        if value > rating:
            best, rating = p, value
    return best


def trials(frame, b, marks, split):
    lines = b["lines"]
    g = frame.g
    groups = model.original_members(b["upstream"], {int(k): v for k, v in b["mapping"].items()}, g)
    for slot, members in groups.items():
        p = model.geom.base.path(lines[slot]) * g
        if np.linalg.norm(p[1] - p[0]) < 1.0:
            continue
        yield lines, slot, members, reference(p, marks, g), "natural"
    rng = np.random.default_rng(old.trials.seed("both-merged-ends/" + split + "/" + b["id"]))
    usable = [
        q for q in marks if np.linalg.norm(np.diff(model.geom.base.path(q), axis=0)) * g >= 3.4
    ]
    for ix in rng.permutation(len(usable))[:2]:
        surveyed = model.geom.base.path(usable[ix]) * g
        if rng.random() < 0.5:
            surveyed = surveyed[::-1]
        u = model.unit(surveyed[1] - surveyed[0])
        n = model.geom.normal(u)
        true_length = np.linalg.norm(surveyed[1] - surveyed[0])
        mid = surveyed.mean(0)
        interval = model.geom.span_at(frame.roof, mid, u, frame.reach)
        if interval is None:
            continue
        room = np.maximum(0, np.array([-interval[0], interval[1]]) - true_length * 0.5)
        # Compete with real hips and roof steps in the existing drawing. Drop close
        # copies of the supervised ridge so the reference itself cannot become an input.
        context = []
        for ln in lines:
            if ln["kind"] == "ridge" and len(ln["points"]) == 2:
                overlap, offset, cos = model.whole.overlap(surveyed, model.geom.base.path(ln) * g)
                if overlap > 0.32 and cos > 0.971 and offset < 0.85:
                    continue
            context.append(ln)
        for mode in ("true-stop", "short", "inherited-overrun", "opposite-errors"):
            shift = np.zeros(2)
            s = int(rng.integers(2))
            if mode == "short":
                shift[s] = -rng.uniform(0.6, 0.65 * true_length)
            if mode in ("inherited-overrun", "opposite-errors"):
                spac = np.flatnonzero(room > 0.65)
                if not len(spac):
                    continue
                s = int(rng.choice(spac))
                shift[s] = rng.uniform(0.6, min(room[s], 7.0))
                if mode == "opposite-errors":
                    shift[1 - s] = -rng.uniform(0.55, 0.5 * true_length)
            # Input geometries are perturbed, while camera pixels, outline and crossing
            # folds remain exactly as captured. The survey is used only as the target.
            q = surveyed + np.array([-shift[0], shift[1]])[:, None] * u
            q = q + rng.normal(0, 0.12) * n + rng.normal(0, 0.065, size=(2, 1)) * n
            if np.linalg.norm(q[1] - q[0]) < 1.25:
                continue
            members = [
                np.array([q[0], q[0] + rng.uniform(0.55, 0.84) * (q[1] - q[0])]),
                np.array([q[0] + rng.uniform(0.16, 0.45) * (q[1] - q[0]), q[1]]),
            ]
            for fr in members:
                fr += rng.normal(0, 0.065, size=(2, 1)) * n
            # A share of the single-fragment examples teach normal skipped endpoints
            # without assuming that every ridge has passed a merge.
            if mode == "short" and rng.random() < 0.65:
                members = [q.copy()]
            trial = context + [
                dict(kind="ridge", points=(q / g).tolist(), score=float(rng.uniform(0.48, 0.95)))
            ]
            yield trial, len(context), members, surveyed, mode


def fold_jobs(split):
    if split not in ("train", "dev"):
        raise ValueError("Fitting is restricted to training/development geography")
    marks = prior.references(split)
    baselines = {r["id"]: r for r in old.corpus.records(WORK / (split + "-parent.jsonl"))}
    return [(split, row, baselines[row["id"]], marks[row["id"]]) for row in dataset.photos(split)]


def extract(job):
    split, row, base, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(dataset.roofs.ROLE, row)
    f = model.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("pair-sampling/" + row["id"]))
    term = []
    pairs = []
    counts = {}
    for drawing, slot, group, truth, mode in trials(f, base, marks, split):
        a, b = [f.candidates(drawing, slot, end, group) for end in (0, 1)]
        if a is None or b is None:
            continue
        seed = model.geom.base.path(drawing[slot]) * g
        ia, ib, x, length = model.pair_features(a, b, seed, group)
        reliability = 1.0 if mode == "natural" else 0.70
        err = [
            (
                np.linalg.norm(z.points - truth[j], axis=1)
                if truth is not None
                else np.full(len(z.points), 30.0)
            )
            for j, z in enumerate((a, b))
        ]
        for z, e in zip((a, b), err, strict=True):
            y = e <= 0.50
            w = (1.0 + 0.45 * (e < 0.22) + 0.30 * ((e > 0.5) & (e < 1.0))) * reliability / len(e)
            term.append((z.features, y, w))
        y = np.zeros(len(ia))
        if truth is not None:
            paths = np.stack((a.points[ia], b.points[ib]), axis=1)
            hit, alignment = old.fit.agreement(paths, truth)
            e0 = err[0][ia]
            e1 = err[1][ib]
            end = (np.exp(-e0 / 0.68) + np.exp(-e1 / 0.68)) * 0.5
            y = 0.43 * alignment + 0.47 * end + 0.10 * np.exp(-np.maximum(e0, e1) / 1.1)
            y[length < 1.0] = 0
        # Expose direct competitors, held tips and hard negatives to the paired learner.
        n = len(y)
        keep = np.unique(
            np.r_[
                0,
                np.flatnonzero((ia == 0) | (ib == 0)),
                np.argsort(-y, kind="stable")[:9],
                rng.choice(n, min(36, n), replace=False),
            ]
        )
        pairs.append((x[keep], y[keep], np.full(len(keep), reliability / len(keep))))
        counts[mode] = counts.get(mode, 0) + 1
        if mode == "natural" and len(group) > 1:
            counts["natural-merge"] = counts.get("natural-merge", 0) + 1

    def concat(samples):
        return tuple(np.concatenate([q[i] for q in samples]) for i in range(3)) if samples else None

    return concat(term), concat(pairs), counts


def fit():
    jobs = fold_jobs("train")
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(extract, jobs, chunksize=3))
    hashes = {}
    samples = {}
    for idx, (name, learner) in enumerate(
        (("terminal", HistGradientBoostingClassifier), ("pair", HistGradientBoostingRegressor))
    ):
        data = [r[idx] for r in rows if r[idx] is not None]
        x, y, w = [np.concatenate([s[i] for s in data]) for i in range(3)]
        w *= len(w) / w.sum()
        samples[name] = len(y)
        print("Fitting", name, x.shape, flush=True)
        h = learner(
            learning_rate=0.075,
            max_iter=155,
            max_depth=5,
            max_leaf_nodes=22,
            min_samples_leaf=23,
            l2_regularization=2.3,
            early_stopping=False,
            random_state=17518,
        ).fit(x, y, sample_weight=w)
        arrays = prior.trees.export(h)
        probe = x[:: max(1, len(x) // 1000)]
        expected = h.decision_function(probe) if idx == 0 else h.predict(probe)
        if not np.allclose(prior.trees.endpoint_score(arrays, probe), expected, atol=1e-8):
            raise ValueError("New weights differ on replay")
        fn = OUT / (name + ".npz")
        np.savez_compressed(fn, **arrays)
        hashes[name] = model.whole.sha(fn)
    counts = {}
    for *_, c in rows:
        for k, n in c.items():
            counts[k] = counts.get(k, 0) + n
    old.corpus.save(
        OUT / "training.json",
        dict(
            parent=dataset.PARENT.name,
            parentManifest=model.whole.sha(dataset.PARENT / "manifest.json"),
            engine=model.whole.sha(Path(model.__file__)),
            trainer=model.whole.sha(Path(__file__)),
            weights=hashes,
            samples=samples,
            trainingRoofs=len(jobs),
            contributingRoofs=sum(r[0] is not None for r in rows),
            trials=counts,
            splitRegistration=model.whole.sha(dataset.roofs.OUT / "enrollment.json"),
            trainingInputs=model.whole.sha(WORK / "train-parent.jsonl"),
            photos="Original registered RGB. Artificial fragment lengths only in training/development drawing controls.",
        ),
    )
    print("Trained", samples, counts, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fit()

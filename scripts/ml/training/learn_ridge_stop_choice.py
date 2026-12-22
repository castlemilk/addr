"""Fit distance-along-crest, physical axis, finite stop and overrun heads on separate roof cells."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_stop_choice as model
from . import learn_merged_crest as previous
from . import stop_choice_roofs as data

old, OUT, WORK = data.old, data.OUT, data.WORK


def training_jobs(split):
    if split not in ("train", "dev"):
        raise ValueError("Only fitting or development roofs have accessible training labels")
    marks = previous.prior.references(split)
    native = data.prior.previous.previous.survey_refs(data.native_rows(split))
    for uid, (_, ms, _) in native.items():
        if uid in marks:
            raise ValueError("Repeated native training roof")
        marks[uid] = [m for m in ms if m["kind"] == "ridge" and len(m["points"]) == 2]
    base = {b["id"]: b for b in old.corpus.records(WORK / (split + "-baseline.jsonl"))}
    rows = data.photos(split)
    if marks.keys() != base.keys() or len(rows) != len(base):
        raise ValueError("Fitting registration failed")
    return [(split, r, base[r["id"]], marks[r["id"]]) for r in rows]


def example_paths(frame, base, marks, rng):
    lines = base["lines"]
    g = frame.g
    groups = model.parent.original_members(
        base["upstream"], {int(k): v for k, v in base["mapping"].items()}, g
    )
    for slot, members in groups.items():
        seed = model.parent.geom.base.path(lines[slot]) * g
        truth = previous.reference(seed, marks, g)
        locked = model.locked_ends(
            lines, slot, base["edits"], {int(k): v for k, v in base["mapping"].items()}
        )
        for side in (0, 1):
            if not locked[side]:
                yield lines, slot, members, truth, side, "native"
    paths = [model.parent.geom.base.path(mark) * g for mark in marks]
    # Use both orientations, natural candidate context and the range of bearing
    # and lateral errors seen on a fragmented crest. Camera pixels are untouched.
    for j in rng.permutation(len(paths))[:3]:
        true = paths[j]
        if rng.random() < 0.5:
            true = true[::-1]
        length = np.linalg.norm(true[1] - true[0])
        if length < 2.3:
            continue
        u = model.parent.unit(true[1] - true[0])
        n = model.parent.geom.normal(u)
        context = []
        for line in lines:
            if line["kind"] == "ridge" and len(line["points"]) == 2:
                share, width, cos = model.parent.whole.overlap(
                    true, model.parent.geom.base.path(line) * g
                )
                if cos > 0.98 and width < 0.54 and share > 0.4:
                    continue
            context.append(line)
        for mode in ("short-near", "short-far", "actual-stop"):
            side = int(rng.integers(2))
            other = 1 - side
            axis = true.copy()
            # The far end can also be short. Its position never supplies the target
            # at the end being learned.
            axis[other] += model.parent.unit(true[side] - true[other]) * rng.choice(
                [0.0, 0.0, rng.uniform(0, 0.29 * length)]
            )
            inward = model.parent.unit(true[other] - true[side])
            if mode == "short-near":
                axis[side] += inward * rng.uniform(0.42, min(2.3, 0.5 * length))
            if mode == "short-far":
                axis[side] += inward * rng.uniform(0.25 * length, 0.70 * length)
            if mode == "actual-stop":
                axis[side] += inward * rng.uniform(-0.18, 0.24)
            axis += rng.normal(0, 0.13) * n
            axis += rng.normal(0, 0.14, size=(2, 1)) * n
            if np.linalg.norm(axis[1] - axis[0]) < 1.1:
                continue
            split_line = dict(
                kind="ridge", points=(axis / g).tolist(), score=float(rng.uniform(0.4, 0.96))
            )
            yield context + [split_line], len(context), [axis.copy()], true, side, mode


def extract(job):
    split, row, b, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(data.roofs.ROLE, row)
    frame = model.parent.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    rows = []
    count = Counter()
    for lines, slot, members, truth, side, mode in example_paths(frame, b, marks, rng):
        z = model.evidence(frame, lines, slot, side, members)
        if z is None:
            continue
        valid = truth is not None
        if valid:
            target = truth[int((truth @ z.outward).argmax())]
            diff = z.points - target
            deviation = diff @ z.outward
            error = np.linalg.norm(diff, axis=1)
            truth_t = z.station[0] - deviation[0]
            inside = z.grid <= truth_t + 0.03
            hit = error <= 0.50
            past = deviation > 0.36
        else:
            error = np.full(len(z.points), 30.0)
            deviation = error.copy()
            inside = np.zeros(len(z.grid), bool)
            hit = np.zeros(len(z.points), bool)
            past = hit.copy()
        weight = 1.0 if mode == "native" else 0.65
        # Learn which observed station is the true stop conditional on a real axis.
        # Give a candidate within one pixel of the mark greater influence than a tie
        # at the edge of the tolerance, and sample a balanced set of competitors.
        npos = max(1, hit.sum())
        nneg = max(1, (~hit).sum())
        w_rank = np.where(hit, 1 / npos, 1 / nneg) * weight
        w_rank[hit] *= 1.0 + 0.65 * np.exp(-error[hit] / 0.18)
        w_rank[(~hit) & (abs(deviation) < 1.1)] *= 1.40
        w_axis = np.full(len(hit), weight / len(hit) * (1 if mode == "native" else 0.38))
        w_risk = np.full(len(hit), weight / len(hit))
        w_risk[past] *= 1.55
        w_risk *= 1 + 0.5 * (abs(deviation) < 1.5)
        w_grid = np.full(len(z.grid), weight / len(z.grid))
        if valid:
            w_grid *= 1 + 1.5 * (abs(z.grid - truth_t) < 1.0)
        rows.append(
            (
                z.features,
                z.profile,
                hit,
                past,
                np.full(len(hit), valid),
                inside,
                w_rank,
                w_risk,
                w_axis,
                w_grid,
            )
        )
        count[mode] += 1
        count[
            "native-real"
            if valid and mode == "native"
            else "native-false"
            if mode == "native"
            else "augmented"
        ] += 1
    return rows, count


def fit():
    jobs = training_jobs("train")
    with ProcessPoolExecutor(6) as workers:
        parts = list(workers.map(extract, jobs, chunksize=2))
    counts = sum((c for _, c in parts), Counter())
    rows = [v for roof, _ in parts for v in roof]
    hashes = {}
    sizes = {}
    for name, xi, yi, wi, matched in (
        ("continue", 1, 5, 9, False),
        ("stop", 0, 2, 6, True),
        ("past", 0, 3, 7, True),
        ("axis", 0, 4, 8, False),
    ):
        records = [r for r in rows if not matched or r[4][0]]
        x = np.concatenate([r[xi] for r in records])
        y = np.concatenate([r[yi] for r in records])
        w = np.concatenate([r[wi] for r in records])
        w *= len(w) / w.sum()
        h = HistGradientBoostingClassifier(
            max_iter=165,
            max_leaf_nodes=23,
            max_depth=5,
            learning_rate=0.069,
            min_samples_leaf=23,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=62317,
        ).fit(x, y, sample_weight=w)
        arrays = previous.prior.trees.export(h)
        test = x[:: max(1, len(x) // 750)]
        if not np.allclose(
            model.parent.endpoint_score(arrays, test), h.decision_function(test), atol=1e-8
        ):
            raise ValueError("Weights failed replay")
        fn = OUT / (name + ".npz")
        np.savez_compressed(fn, **arrays)
        hashes[name] = model.parent.whole.sha(fn)
        sizes[name] = [len(y), int(y.sum())]
        print(name, len(y), int(y.sum()), flush=True)
    old.corpus.save(
        OUT / "training.json",
        dict(
            parent=data.PARENT.name,
            parentManifest=model.parent.whole.sha(data.PARENT / "manifest.json"),
            engine=model.feature_signature(),
            trainingProgram=model.parent.whole.sha(Path(__file__)),
            weights=hashes,
            samplesAndPositives=sizes,
            roofs=len(jobs),
            contributingRoofs=sum(bool(r) for r, _ in parts),
            nativeAdditional=len(data.native_rows("train")),
            trials=dict(counts),
            source=model.parent.whole.sha(WORK / "train-baseline.jsonl"),
            photos="Original RGB. Perturbations affect training fragment geometry only. No diagnostic or held-out tips enter fitting.",
        ),
    )
    print("fitted", len(jobs), counts, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fit()

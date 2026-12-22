"""Fit a review-slot comparison and choose its displacement margin on separate geographic validation roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np

from .. import valley_branches
from .. import valley_check_selection as selection
from ..evaluate_valley_junctions import read
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import heldout_linz_branches as linz
from . import swiss_valley_labels as survey
from . import train_fold_retrace as nz
from .heldout_valley_roofs import surveyed_valleys
from .train_valley_branches import export
from .train_valley_junctions import registered_roofs, world_points
from .valley_endpoint_cases import WORK, batches, bern_sets, nz_sets, source_digest


def swiss_classes(points, transform, triangles):
    return survey.classify(transform(points), triangles) if len(points) else np.empty(0, int)


def nz_coordinates(points, gsd):
    return gsd * np.asarray(points).reshape(-1, 2, 2)


def nz_classes(points, mask, offset, gsd, surface, ground):
    if not len(points):
        return np.empty(0, int)
    classes = nz.height_labels(points, mask, offset, gsd, surface, ground)
    # Use common observations for scoring both countries: trough, contradicted, unknown.
    return np.where(classes == 3, 1, np.where(classes >= 0, 0, -1))


def labeled_roofs(job):
    key, group = job
    cv2.setNumThreads(1)
    if group == "bern":
        folder, spec = bern_sets()[key]
        for ident, image, roof, gsd, shift, triangles in registered_roofs(folder, key, spec):
            transform = partial(world_points, shift=shift, gsd=gsd)
            classify = partial(swiss_classes, transform=transform, triangles=triangles)
            yield str(ident), image, roof, gsd, surveyed_valleys(triangles), transform, classify
    else:
        for image, roof, gsd, mask, offset, height, ground, refs, row in linz.reference_roofs(
            nz_sets()[job]
        ):
            transform = partial(nz_coordinates, gsd=gsd)
            classify = partial(
                nz_classes, mask=mask, offset=offset, gsd=gsd, surface=height, ground=ground
            )
            yield str(row["building"]), image, roof, gsd, refs, transform, classify


def score_choices(pair, *, automatic, refs, coordinates, labels):
    indices = [*range(automatic), *[j + automatic for j in pair]]
    chosen = [coordinates[j] for j in indices]
    pairs = line_match_pairs(refs, chosen)
    used = {j for _, j in pairs}
    wrong = sum(int(labels[i] in (0, 2)) for j, i in enumerate(indices) if j not in used)
    metres = coverage(refs, chosen)["human"]["matchedM"] if refs else 0.0
    return [len(pairs), wrong, round(metres, 4)]


def ballot(job):
    key, group = job
    path = WORK / (key + "-" + group + "-length-ballots.json")
    input_path = WORK / (key + "-" + group + ".json")
    previous = read(input_path)
    records = []
    is_validation = job in batches("validation")
    for ident, photo, roof, g, refs, to_world, types in labeled_roofs(job):
        entry = previous["roofs"][ident]
        tr = entry["trace"]
        curr, orig = entry["shortlist"], entry["previousSurvey"]
        alternatives = selection.entries(curr, orig, tr, tr["lines"], g)
        if not alternatives:
            records.append(dict(marked=len(refs)))
            continue
        typed = [r["points"] for r in tr["lines"] if r["kind"] == "valley"]
        p = np.array(typed + [r["points"] for r in alternatives])
        n = len(typed)
        coordinates = to_world(p).tolist()
        labels = types(p)
        choices = selection.options(alternatives, curr, orig, tr, g)

        score = partial(
            score_choices, automatic=n, refs=refs, coordinates=coordinates, labels=labels
        )
        # Credit a branch for the extra true mark it can contribute beside typed lines.
        baseline, _, pre_length = score([])
        individual = [score([i]) for i in range(len(alternatives))]
        gains = [v[0] > baseline for v in individual]
        lengths = [round(max(0, v[2] - pre_length), 4) for v in individual]
        records.append(
            dict(
                marked=len(refs),
                x=selection.features(photo, roof, g, alternatives, orig, tr).round(6).tolist(),
                match=gains,
                metres=lengths,
                wrong=np.isin(labels[n:], (0, 2)).tolist(),
                choices=choices,
                scores=[score(pair) for pair in choices] if is_validation else [],
            )
        )
    atomic_json(path, dict(sourceDigest=source_digest(key, group), roofs=records))
    print(key, group, len(records), flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    def by_stage(stage):
        out = []
        for key, group in batches(stage):
            p = read(WORK / (key + "-" + group + "-length-ballots.json"))
            if p["sourceDigest"] != source_digest(key, group):
                raise ValueError("Source changed")
            out.extend((group, r) for r in p["roofs"])
        return out

    train = by_stage("train")
    validation = by_stage("validation")
    examples = [(g, r) for g, r in train if "x" in r]
    x = np.concatenate([r["x"] for g, r in examples])
    y = np.concatenate([r["match"] for g, r in examples])
    fp = np.concatenate([r["wrong"] for g, r in examples]) & ~y
    metres = np.concatenate([r["metres"] for g, r in examples])
    nz_mask = np.concatenate([np.full(len(r["x"]), g != "bern") for g, r in examples])
    weights = np.where(nz_mask, 0.5 / nz_mask.sum(), 0.5 / (~nz_mask).sum()) * len(x)
    params = {}
    with threadpool_limits(limits=2):
        for prefix, labels in (("match_", y), ("wrong_", fp)):
            model = HistGradientBoostingClassifier(
                max_iter=65,
                max_leaf_nodes=10,
                max_depth=4,
                min_samples_leaf=36,
                learning_rate=0.075,
                l2_regularization=4,
                early_stopping=False,
                random_state=321,
            )
            model.fit(x, labels, sample_weight=weights)
            head = export(model)
            assert np.allclose(
                valley_branches.probabilities(x[::99], head), model.predict_proba(x[::99])[:, 1]
            )
            params.update({prefix + k: v for k, v in head.items()})
        predicted = HistGradientBoostingRegressor(
            max_iter=80,
            max_leaf_nodes=12,
            max_depth=5,
            min_samples_leaf=32,
            learning_rate=0.07,
            l2_regularization=4,
            early_stopping=False,
            random_state=321,
        )
        predicted.fit(x, np.minimum(15, metres), sample_weight=weights)
        head = export(predicted)
        assert np.allclose(valley_branches.tree_scores(x[::99], head), predicted.predict(x[::99]))
        params.update({"metres_" + k: v for k, v in head.items()})
    records = [(g, r) for g, r in validation if "x" in r]
    sizes = [len(r["x"]) for _, r in records]
    hit, wrong, lengths = selection.utility(np.concatenate([r["x"] for _, r in records]), params)
    start = 0
    data = []
    for (region, r), size in zip(records, sizes, strict=True):
        choices = np.asarray(r["choices"])
        ind = np.arange(start, start + size)[choices]
        delta = np.array([len(set(p) - set(choices[0])) for p in choices])
        data.append(
            (
                0 if region == "bern" else 1,
                hit[ind].sum(axis=1),
                wrong[ind].sum(axis=1),
                lengths[ind].sum(axis=1),
                delta,
                np.array(r["scores"]),
            )
        )
        start += size
    grid = []
    for penalty in (0, 0.15, 0.4, 0.85):
        for weight in (0, 0.06, 0.16, 0.35):
            for margin in (0, 0.025, 0.08, 0.18, 10.0):
                counts = np.zeros((2, 3))
                swaps = 0
                for region, a, b, m, d, res in data:
                    j = int(np.argmax(a + weight * m - penalty * b - margin * d))
                    counts[region] += res[j]
                    swaps += d[j]
                grid.append(
                    dict(
                        penalty=penalty,
                        lengthWeight=weight,
                        margin=margin,
                        byRegion=counts.round(4).tolist(),
                        replacements=int(swaps),
                    )
                )
    baseline = np.array(grid[4]["byRegion"])

    def gain(r):
        return np.asarray(r["byRegion"]) - baseline

    eligible = [
        r
        for r in grid
        if np.all(gain(r)[:, 0] >= 0)
        and np.all(gain(r)[:, 1] <= 0)
        and np.all(gain(r)[:, 2] >= -0.001)
    ]

    def objective(r):
        d = gain(r)
        return (
            min(d[:, 0] / np.maximum(1, baseline[:, 0]) + d[:, 2] / np.maximum(1, baseline[:, 2])),
            sum(d[:, 0] / np.maximum(1, baseline[:, 0]) + d[:, 2] / np.maximum(1, baseline[:, 2])),
            -sum(d[:, 1] / np.maximum(1, baseline[:, 1])),
            r["margin"],
        )

    winner = max(eligible, key=objective)
    sha = nz.save_arrays(
        selection.WEIGHTS,
        **params,
        **{k: np.array(winner[k]) for k in ("margin", "penalty", "lengthWeight")},
    )

    def counts(rs):
        return {
            loc: dict(
                roofs=sum(1 for g, r in rs if (g == "bern") == b),
                valleys=sum(r["marked"] for g, r in rs if (g == "bern") == b),
            )
            for loc, b in (("Bern", True), ("Christchurch", False))
        }

    atomic_json(
        selection.WEIGHTS.with_suffix(".json"),
        dict(
            checkpointSha256=sha,
            training=counts(train),
            validation=counts(validation),
            features=x.shape[1],
            observations=len(x),
            matchedExamples=int(y.sum()),
            wrongExamples=int(fp.sum()),
            trainingAreas=batches("train"),
            validationAreas=batches("validation"),
            baseline=baseline.tolist(),
            selected=winner,
            calibration=grid,
        ),
    )
    print("frozen policy", winner, "baseline", baseline.tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "validation", "fit"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(ballot, batches(args.stage)))

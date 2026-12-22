"""Calibrate a second, area-based check on small rectangular terrace joins."""

from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .. import roof_end_surfaces, roof_terrace_annex
from .. import roof_terrace_steps as steps
from ..roof_terrace_evidence import RoofImage
from ..roof_terrace_steps import rank_scores
from ..roof_terrace_weights import probabilities
from . import terrace_samples as data
from .fit_terrace_routing import freeze
from .small_eave_returns import read, shell, write
from .swiss_valley_labels import classify


def sample(split):
    draws = []
    with np.load(data.WORK / "step-weights.npz", allow_pickle=False) as f:
        line_weights = dict(f)
    for tile in data.GROUPS[split]:
        folder = data.WORK / ("annex" + split) / tile
        answers = read(folder / "answers.json")
        for row in read(folder / "inputs.json"):
            uid, g = row["id"], row["g"]
            roof = shell(row)
            joins = list(roof_end_surfaces.projections(roof, g))
            if not joins:
                continue
            ans = answers[uid]
            world = (np.array(joins)[:, [0, 3]] - ans["pixelOrigin"]) * [g, -g]
            ys = classify(world, np.array(ans["mesh"]))
            im, peers = data.bank.aerial.photographs(folder, row)
            readers = [RoofImage(p, roof, g) for p in [im, *peers]]
            for shape, y in zip(joins, ys, strict=True):
                if y < 0:
                    continue
                values = [roof_terrace_annex.features(r, shape) for r in readers]
                if all(v is not None for v in values):
                    edge = [
                        probabilities(
                            "step",
                            steps.features(r, (shape[None, [0, 3]] - r.origin) * r.scale),
                            line_weights,
                        )[0, 1]
                        for r in readers
                    ]
                    draws.append((uid, int(y == 2), np.array(values), np.array(edge)))
    return draws


def fit():
    train, validation = (sample(s) for s in ("train", "validation"))
    if {u for u, *_ in train} & {u for u, *_ in validation}:
        raise ValueError("Repeated annex across splits")
    counts = Counter(u for u, _, views, _ in train for _ in views)
    estimator = ExtraTreesClassifier(
        n_estimators=96, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=731
    )
    estimator.fit(
        np.concatenate([v for _, _, v, _ in train]),
        [y for _, y, v, _ in train for _ in v],
        sample_weight=[1 / counts[u] for u, _, v, _ in train for _ in v],
    )
    params = freeze(estimator, "annex")
    np.savez_compressed(data.WORK / "annex-weights.npz", **params)
    votes = [probabilities("annex", v, params)[:, 1] for _, _, v, _ in validation]
    labels = np.array([y for _, y, _, _ in validation])
    combined = [np.sqrt(v * edge) for v, (_, _, _, edge) in zip(votes, validation, strict=True)]
    # Admit a surface specialist only with enough independent examples and at
    # least 85% precision on its own held-out building joins.
    policy = {}
    for name in ("single", "paired", "primaryWithVeto", "surfaceAndSeam"):
        if name == "surfaceAndSeam":
            scores = np.array([rank_scores(v[None])[0] for v in combined])
        elif name == "primaryWithVeto":
            scores = np.array([v[0] if v.min() >= 0.5 else -1 for v in votes])
        else:
            scores = np.array(
                [
                    v[0] if name == "single" else rank_scores(v[None])[0] if len(v) > 1 else -1
                    for v in votes
                ]
            )
        policy[name] = dict(cut=None, correct=0, drawn=0)
        for cut in np.arange(0.35 if name == "surfaceAndSeam" else 0.50, 1, 0.025):
            keep = scores >= cut
            if keep.sum() >= 5 and labels[keep].mean() >= 0.85:
                policy[name] = dict(
                    cut=round(float(cut), 3), correct=int(labels[keep].sum()), drawn=int(keep.sum())
                )
                break
    recall_scores = np.array([rank_scores(v[None])[0] for v in combined])
    policy["review"] = {"cut": None}
    for cut in np.arange(0.75, 0.09, -0.025):
        keep = recall_scores >= cut
        if keep.any() and labels[keep].sum() >= 0.75 * labels.sum() and labels[keep].mean() >= 0.60:
            policy["review"] = dict(
                cut=round(float(cut), 3), correct=int(labels[keep].sum()), drawn=int(keep.sum())
            )
            break
    report = dict(
        trainRoofs=len({r[0] for r in train}),
        validationRoofs=len({r[0] for r in validation}),
        trainJoins=len(train),
        validationJoins=len(validation),
        trueTrain=sum(r[1] for r in train),
        trueValidation=int(labels.sum()),
        policy=policy,
    )
    write(data.WORK / "annex-fit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    fit()

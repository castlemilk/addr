"""Test whether explicitly named local human strokes can rank two additional valley checks per roof.

Train separate small classifiers for each geographic fold. Keeping every held-area image and
stroke out of fitting also protects the neighbouring Cambridge captures and shared tile.
The benchmark's production model remains geographically independent of all local marks.
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from shapely.geometry import Polygon

from .. import fold_retrace as base
from .. import fold_valleys
from .. import scene_roof_network as network
from ..evaluate_valleys import compare, human_cases, valleys
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_fold_model import compose
from ..scene_training import atomic_json
from ..valley_priority import old_pool, optical_overlap as evidence

GROUPS = {
    "house-25822": "Greenville",
    "house-30286": "Cambridge",
    "house-30296": "Cambridge",
    "roof_training_250-29789": "Cambridge",
    "mooroolbark-50011498-17-118443-80412": "shared tile",
}
NAMES = (
    "length",
    "axis_error",
    "reentrant_alignment",
    "convex_alignment",
    "native_edge_support",
    "survey_valley",
    "survey_step",
    "geometric_valley",
    "geometric_hip",
    "geometric_ridge",
)
FOLDER = Path("docs/mooroolbark-residential/valley-training")


def describe(lines, roof, gsd, detected, survey, geometric):
    size, axes, _ = base._directions(lines)
    geom = base._corners(roof, lines, axes, gsd)
    concave, convex, _, _ = fold_valleys._corner_context(roof, lines, axes, gsd)
    image = evidence(lines, detected, gsd)

    def best(mat):
        return mat.max(axis=1, initial=0)

    return np.column_stack(
        (
            np.log1p(size * gsd),
            geom[1],
            concave,
            convex,
            best(image),
            best(image * survey[:, 1]),
            best(image * survey[:, 2]),
            *(best(evidence(lines, pool, gsd)) for pool in geometric),
        )
    )


def inputs(scene, obj, photo):
    forward, gsd = network.grid(scene)
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    # Both the raw candidates and their sources can be recreated with every human edit hidden.
    detected, x, _ = fold_valleys.candidates(photo, roof, gsd)
    survey = base.probabilities(
        fold_valleys.features(photo, roof, gsd, detected, x), fold_valleys.checkpoint()[0]
    )
    prior = network.machine_lines(obj, forward)
    geometric = [
        np.array([r["points"] for r in prior if r["kind"] == kind]).reshape(-1, 2, 2)
        for kind in ("valley", "hip", "ridge")
    ]
    trace = base.scene_prediction(scene, obj, photo, branches=False)
    combined = compose(scene, obj, photo, trace)["lines"] if trace else prior
    typed = np.array([r["points"] for r in combined if r["kind"] == "valley"]).reshape(-1, 2, 2)
    candidates = old_pool(roof, gsd, prior, typed, detected)
    return candidates, typed, (roof, gsd, detected, survey, geometric)


def fit(features, labels):
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 0.10)
    x = (features - mean) / scale
    pos = labels.sum()
    weight = np.where(labels, len(labels) / (2 * pos), len(labels) / (2 * (len(labels) - pos)))

    def objective(beta):
        logits = x @ beta[1:] + beta[0]
        error = weight * (expit(logits) - labels) / len(labels)
        loss = np.average(weight * (np.logaddexp(0, logits) - labels * logits)) + 0.20 * (
            beta[1:] @ beta[1:]
        )
        return loss, np.r_[error.sum(), x.T @ error + 0.40 * beta[1:]]

    solution = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="BFGS")
    if not solution.success:
        raise ValueError(solution.message)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": solution.x.tolist()}


def main():
    data = []
    for record, scene, obj, refs, checked, photo in human_cases(Path("data")):
        candidates, typed, context = inputs(scene, obj, photo)
        forward, _ = network.grid(scene)
        labels = [
            (k, p)
            for k, p in refs
            if k in ("valley", "ridge", "hip") and np.linalg.norm(np.subtract(p[1], p[0])) > 0.05
        ]
        strokes = np.asarray([np.c_[p, [1, 1]] @ forward for _, p in labels])
        data.append(
            {
                "scene": scene["id"],
                "object": obj["id"],
                "group": GROUPS[scene["id"]],
                "frame": np.asarray(scene["pixel_to_meters"]),
                "refs": refs,
                "checked": checked,
                "typed": typed,
                "positions": candidates,
                "features": describe(candidates, *context),
                "strokes": describe(strokes, *context),
                "labels": np.asarray([k == "valley" for k, _ in labels]),
                "reviewSha256": record["reviewSha256"],
            }
        )
    models, rows = {}, []
    for group in sorted(set(GROUPS.values())):
        train = [r for r in data if r["group"] != group]
        held = [r for r in data if r["group"] == group]
        x = np.concatenate([r["strokes"] for r in train])
        y = np.concatenate([r["labels"] for r in train])
        params = fit(x, y)
        models[group] = {
            "trainedOn": [r["object"] for r in train],
            "heldOut": [r["object"] for r in held],
            "humanValleyStrokes": int(y.sum()),
            "humanHipRidgeStrokes": int((~y).sum()),
            **params,
        }
        for r in held:
            features = r["features"]
            logits = (features - params["mean"]) / params["scale"] @ params["weights"][1:] + params[
                "weights"
            ][0]
            results = {}
            guesses = {}
            # The same budget, candidate geometry and existing graph are used by both rankers.
            for name, scores in (
                ("surveyRanking", features[:, NAMES.index("survey_valley")]),
                ("humanTrainedRanking", logits),
            ):
                chosen = r["positions"][np.argsort(-scores, kind="stable")[:2]]
                guesses[name] = chosen.round(4).tolist()
                prediction = np.concatenate((r["typed"], chosen))
                metric = valleys([{"points": p, "kind": "valley"} for p in prediction], r["frame"])
                results[name] = compare(r["refs"], metric, r["checked"])
            all_candidates = valleys(
                [
                    {"points": p, "kind": "valley"}
                    for p in np.concatenate((r["typed"], r["positions"]))
                ],
                r["frame"],
            )
            reachable = line_match_pairs([p for k, p in r["refs"] if k == "valley"], all_candidates)
            rows.append(
                {
                    "markedWithAnyReviewCandidate": len(reachable),
                    "object": r["object"],
                    "scene": r["scene"],
                    "heldArea": group,
                    "reviewSha256": r["reviewSha256"],
                    "reviewCandidates": guesses,
                    **results,
                }
            )
    totals = {
        k: {key: round(sum(r[k][key] for r in rows), 4) for key in rows[0][k]}
        for k in ("surveyRanking", "humanTrainedRanking")
    }
    all_strokes = np.concatenate([r["strokes"] for r in data])
    all_labels = np.concatenate([r["labels"] for r in data])
    candidate = {
        **fit(all_strokes, all_labels),
        "humanValleyStrokes": int(all_labels.sum()),
        "humanHipRidgeStrokes": int((~all_labels).sum()),
        "use": "future unseen roofs only; no in-sample accuracy reported",
    }
    report = {
        "markedWithAnyReviewCandidate": sum(r["markedWithAnyReviewCandidate"] for r in rows),
        "candidateForUnseenRoofs": candidate,
        "surveyCheckpointSha256": fold_valleys.checkpoint()[1],
        "groupByScene": GROUPS,
        "modelFeatures": NAMES,
        "maximumExtraReviewLinesPerRoof": 2,
        "foldModels": models,
        "heldOutRoofs": rows,
        "totals": totals,
        "status": "offline cross-validation of review ranking; automatic roof drawings use the geographically separate model",
    }
    FOLDER.mkdir(exist_ok=True, parents=True)
    atomic_json(FOLDER / "human-trained-ranking.json", report)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()

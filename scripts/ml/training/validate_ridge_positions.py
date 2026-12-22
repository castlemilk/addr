"""Freeze the native position edit only after replaying the full wing detector on validation roofs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import ridge_position as pos
from .. import roof_ridge_spans as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from .edit_crest_weights import write_atomic_npz
from .edit_wing_ridges import WORK, parameters, parent_engine, publish
from .evaluate_roof_crests import marks, metric_coords, read
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs, roof_cases

# A cap crosses the predicted ridge sideways; a nearby junction can shorten or extend it.
# Validate these two physically different changes separately as well as together.
FRACTIONS = (
    (0, 0),
    (0, 0.35),
    (0, 0.65),
    (0, 1),
    (0.35, 0),
    (0.65, 0),
    (1, 0),
    (0.35, 0.35),
    (0.65, 0.65),
    (1, 1),
)


def adjusted(weights, factors):
    result = np.array(weights, dtype=np.float32)
    result[:-1] *= factors[0]
    result[-1] *= factors[1]
    return result


def area(job):
    cv2.setNumThreads(1)
    card = read(WORK / "wing-operating.json")
    weights = parameters(WORK / "fitted.npz")
    w = np.array(read(WORK / "position.json")["weights"], np.float32)
    counts = np.zeros((len(FRACTIONS), 2, 4))
    for _, photo, roof, g, refs, _, _ in roof_cases(job):
        base = model.parent.predict(photo, roof, g)
        ranked = model.scored(model.evidence(photo, roof, g, parent_engine(), base), weights)
        prepared = pos.prepare(photo, roof, g, base)
        gt = metric_coords(refs["ridge"], g)
        seen = {}
        for i, f in enumerate(FRACTIONS):
            before = pos.apply(photo, roof, g, base, adjusted(w, f), int(any(f)), prepared)
            out = model.drawing(before, ranked, g, card)
            for j, row in enumerate((out, out["reviewCrests"])):
                points = metric_coords(marks(row["lines"], "ridge"), g)
                key = np.asarray(points, dtype=np.float64).tobytes()
                if key not in seen:
                    seen[key] = (
                        len(line_match_pairs(gt, points)),
                        coverage(gt, points)["human"]["matchedM"],
                    )
                hits, covered = seen[key]
                counts[i, j] += np.array([len(gt), len(points), hits, covered])
    return job, counts


def run():
    import torch

    training = read(WORK / "position.json")
    with ProcessPoolExecutor(6) as pool:
        areas = list(pool.map(area, jobs("validation")))
    total = sum(c for _, c in areas)
    allowed = np.ones(len(FRACTIONS), bool)
    for bern in (True, False):
        c = sum(c for j, c in areas if j[1].endswith("bern") == bern)
        # Position changes may not reduce the automatic number of matches in either region.
        allowed &= c[:, 0, 2] >= c[0, 0, 2]
    allowed &= total[:, 0, 3] >= total[0, 0, 3]
    pick = max(
        np.flatnonzero(allowed),
        key=lambda i: (total[i, 0, 2], total[i, 0, 3], total[i, 1, 2], -sum(FRACTIONS[i])),
    )
    data = parameters(WORK / "fitted.npz")
    data["position"] = adjusted(training["weights"], FRACTIONS[pick])
    write_atomic_npz(WORK / "located.npz", data)
    portable = publish(WORK / "located.npz", "native")
    pack = torch.load(WORK / "fitted.pt", weights_only=True, map_location="cpu")
    pack["wingRidgePosition"] = torch.from_numpy(data["position"])
    torch.save(pack, WORK / "located.pt")
    editable = publish(WORK / "located.pt", "editable")
    card = read(WORK / "wing-operating.json")
    card.update(
        checkpointSha256=digest(portable),
        weightsFile=portable.name,
        trainingFile=editable.name,
        trainingFileSha256=digest(editable),
        inferenceSha256=digest(Path(model.__file__)),
        positionInferenceSha256=digest(Path(pos.__file__)),
        positionEdit=dict(
            fraction=int(any(FRACTIONS[pick])),
            axes=FRACTIONS[pick],
            fittedWeights=training["weights"],
            weights=data["position"].tolist(),
            features=training["features"],
            trainingStrokes=training["matchedTrainingStrokes"],
            contributingRoofs=training["contributingRoofs"],
            validationFractions=FRACTIONS,
            validation=total.tolist(),
        ),
    )
    atomic_json(model.REGISTRATION, card)
    print(
        "Position fractions (automatic marked, predicted, matched, metres covered)",
        [(f, c[0].round(2).tolist()) for f, c in zip(FRACTIONS, total, strict=True)],
        "chosen",
        FRACTIONS[pick],
        flush=True,
    )


if __name__ == "__main__":
    run()

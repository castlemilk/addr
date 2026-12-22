"""Calibrate the raised-gable stop on the same nine development tiles."""

from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_gable_returns as trial
from .train_joint_pitches import MODEL, OUT, prior, samples
from .validate_valley_geographies import digest, write
from .valley_span_metrics import measure


def calibrate():
    dev = {r["id"]: r for r in prior.groups()[1]}
    w = trial.joint.weights()[1]
    results = []
    for r, z in samples("calibration"):
        x = z["x"]
        p, score, _ = trial.joint.rank(x, w)
        if score.max() < 0.0 or p.mean(1).max() < 0.21 or x[0, 0, -4] < 0.86:
            continue
        row = dev[r["id"]]
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        g = row["metresPerPixel"]
        if len(roof.exterior.coords) > 16:
            continue
        photo = prior.image(row)
        align = trial.geom.image.edge.planes.registration.locate(photo, roof, g)
        offset = np.array(align["offset"] if align else [0, 0])
        ctx = trial.geom.image.context(photo, roof, g, offset, r["family"] == "mixed")
        fit = trial.hypotheses(ctx, z["o"], z["tips"], x, w)
        if not fit or not trial.accept(fit, ctx, 1.0):
            continue
        h = trial.build(dict(lines=[]), roof, g, ctx, fit)
        if not h:
            continue
        q = measure(
            z["truth"].tolist(), [[fit["centre"].tolist(), v.tolist()] for v in fit["ends"]]
        )
        results.append(
            dict(
                id=r["id"],
                quality=fit["quality"],
                matches=len(q["matches"]),
                coveredM=q["coveredM"],
                unsupportedM=q["unsupportedM"],
            )
        )
    cuts = {}
    for value in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]:
        rows = [r for r in results if r["quality"] >= value]
        matches = sum(r["matches"] for r in rows)
        false = len(rows) * 4 - matches
        cuts[value] = dict(
            matched=matches, extra=false, roofs=len(rows), utility=matches - 2 * false
        )
    cut = max(cuts, key=lambda key: (cuts[key]["utility"], key))
    print(results, cuts, cut, flush=True)
    if cuts[cut]["utility"] <= 0:
        raise ValueError("No suitable threshold")
    report = OUT / "returns-calibration.json"
    write(report, dict(rows=results, scores=cuts))
    write(
        trial.POLICY,
        dict(
            code=digest(Path(trial.__file__)),
            model=digest(MODEL.with_suffix(".json")),
            calibration=digest(report),
            minimum=cut,
        ),
    )


if __name__ == "__main__":
    calibrate()

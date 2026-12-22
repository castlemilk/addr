"""Set the two acceptance thresholds on the development tiles, before any evaluation."""

from pathlib import Path

import numpy as np

from .. import roof_joint_pitches as model
from .train_joint_pitches import MODEL, OUT, WORK, samples
from .validate_valley_geographies import digest, read, write
from .valley_span_metrics import measure


def calibrate():
    card = read(OUT / "trained.json")
    if (
        digest(MODEL.with_suffix(".npz")) != card["sha256"]
        or digest(WORK / "examples/index.json") != card["index"]
    ):
        raise ValueError("Weights or examples changed")
    with np.load(MODEL.with_suffix(".npz")) as f:
        w = dict(f)
    predictions = {"cross": [], "tee": []}
    for r, z in samples("calibration"):
        selected = model.junction(z["x"], w, dict(cross=0.72, tee=1.15))
        if not selected:
            continue
        i, order, _, score = selected
        key = "cross" if len(order) == 8 else "tee"
        lines = [[z["o"][i].tolist(), z["tips"][i, k].tolist()] for k in order if k % 2]
        result = measure(z["truth"].tolist(), lines)
        n = len(result["matches"])
        predictions[key].append(
            dict(
                id=r["id"],
                score=score,
                matched=n,
                extra=len(lines) - n,
                full=len(result["whole"]),
                covered=result["coveredM"],
                unsupported=result["unsupportedM"],
            )
        )
    policy = {}
    metrics = {}
    for k, cuts in [
        ("cross", [0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25, 1.35]),
        ("tee", [1.2, 1.3, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65]),
    ]:
        scores = []
        for cut in cuts:
            valid = [r for r in predictions[k] if r["score"] >= cut]
            totals = {
                name: round(sum(z[name] for z in valid), 4)
                for name in ("matched", "extra", "full", "covered", "unsupported")
            }
            utility = (
                totals["matched"]
                - 3 * totals["extra"]
                + 0.2 * totals["full"]
                - 0.20 * totals["unsupported"]
            )
            scores.append(
                dict(**totals, utility=round(utility, 4), roofs=len(valid), threshold=cut)
            )
        best = max(scores, key=lambda r: (r["utility"], r["threshold"]))
        if best["utility"] <= 0:
            raise ValueError("No credible fit")
        policy[k] = best["threshold"]
        metrics[k] = scores
        print(k, best, flush=True)
    write(OUT / "calibration.json", dict(scores=metrics, raw=predictions))
    card.update(
        policy=policy,
        guard=digest(Path(model.parent.__file__)),
        inference=digest(Path(model.__file__)),
        selection=digest(OUT / "calibration.json"),
    )
    write(MODEL.with_suffix(".json"), card)
    model.weights.cache_clear()
    model.weights()


if __name__ == "__main__":
    calibrate()

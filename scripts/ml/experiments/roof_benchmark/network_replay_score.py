"""Compare a frozen connected fold proposal with independent marks on the same image."""

import argparse
import math
from pathlib import Path

import numpy as np

from ...scene_experiment import digest
from .fold_coverage import coverage
from .pilot_line_replay import freeze, read
from .reviews import unique_line_matches


def compare(prediction, reference):
    if (
        prediction["sourceSha256"] != reference["sourceSha256"]
        or reference["frame"] != "native crop pixels"
    ):
        raise ValueError("Reference must use the same original image and crop coordinates")
    gsd = float(prediction["gsd"])
    if not math.isfinite(gsd) or gsd <= 0:
        raise ValueError("Positive metres per pixel required")
    scores = {}
    for name, drawing in (
        ("before", prediction["baseline"]),
        ("after", prediction["reviewNetwork"]),
    ):
        scores[name] = {}
        for kind in ("ridge", "valley", "hip"):
            expected = [
                np.asarray(r["points"]) * gsd for r in reference["lines"] if r["kind"] == kind
            ]
            proposed = [
                np.asarray(r["points"]) * gsd for r in drawing["lines"] if r["kind"] == kind
            ]
            scores[name][kind] = {
                "matched": unique_line_matches(expected, proposed),
                "marked": len(expected),
                "proposed": len(proposed),
                **coverage(expected, proposed),
            }
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(read(args.prediction), read(args.reference))
    print(
        freeze(
            args.out,
            {
                "referenceSha256": digest(args.reference),
                "predictionSha256": digest(args.prediction),
                "comparison": result,
            },
        )
    )

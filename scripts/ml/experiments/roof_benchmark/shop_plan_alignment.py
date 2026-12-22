"""Register a scanned shop plan to external controls with one scale, rotation and translation."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import Polygon


def register_plan(image_points, map_points):
    """Coordinates are native image pixels (y down) and local east/north metres (y up)."""
    pixels, metres = [np.asarray(points, dtype=float) for points in (image_points, map_points)]
    if pixels.ndim != 2 or pixels.shape != metres.shape or pixels.shape[1] != 2 or len(pixels) < 3:
        raise ValueError("Supply at least three matched external control points")
    for points in (pixels, metres):
        if (
            not np.isfinite(points).all()
            or len(np.unique(points, axis=0)) != len(points)
            or np.linalg.matrix_rank(points - points[0]) != 2
        ):
            raise ValueError("External controls must be finite, distinct and span the site")

    def fit(src, dst):
        # This matrix flips the vertical image axis. Both axes share the same fitted scale.
        x, y = src.T
        ones, zeros = np.ones(len(src)), np.zeros(len(src))
        design = np.vstack(
            [np.column_stack([x, y, ones, zeros]), np.column_stack([-y, x, zeros, ones])]
        )
        (a, b, tx, ty), _, rank, _ = np.linalg.lstsq(design, dst.T.ravel(), rcond=None)
        if rank != 4 or np.hypot(a, b) <= 0:
            raise ValueError("Cannot determine a rigidly oriented plan scale")
        return np.array([[a, b], [b, -a]]), np.array([tx, ty])

    matrix, offset = fit(pixels, metres)
    residuals = np.linalg.norm(pixels @ matrix.T + offset - metres, axis=1)
    withheld = []
    for i, point in enumerate(pixels):
        keep = np.arange(len(pixels)) != i
        local, shift = fit(pixels[keep], metres[keep])
        withheld.append(float(np.linalg.norm(local @ point + shift - metres[i])))
    return {
        "transform": [*matrix.ravel().tolist(), *offset.tolist()],
        "metresPerPixel": float(np.linalg.norm(matrix[0])),
        "controlRmsM": float(np.sqrt(np.mean(residuals**2))),
        "leaveOneControlOutMaxM": max(withheld),
        "withheldControlErrorsM": withheld,
    }


def bay_from_plan(vertices, registration):
    bay = Polygon(vertices)
    if bay.is_empty or not bay.is_valid or bay.area <= 0:
        raise ValueError("Invalid traced bay")
    return affine_transform(bay, registration["transform"])


def compare_readings(case):
    """Recompute the paired results from the frozen external controls and blind image vertices."""
    plan = case["archivedPlanTest"]
    rows = {row["unit"]: row for row in case["rows"]}
    units = plan["comparableUnits"]
    if not units or len(set(units)) != len(units):
        raise ValueError("A paired plan test requires distinct comparable units")
    result = {
        "roof": mean(
            abs(rows[u]["roofCoveredAreaM2"] - rows[u]["advertisedFloorAreaM2"]) for u in units
        )
    }
    for name, review in plan["reviewers"].items():
        registration = register_plan(review["outer"], plan["externalRegisteredControlsM"])
        result[name] = mean(
            abs(
                bay_from_plan(review["bays"][u], registration).area
                - rows[u]["advertisedFloorAreaM2"]
            )
            for u in units
        )
    return {"units": units, "meanAbsoluteErrorM2": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare_readings(json.loads(args.case.read_bytes())), indent=2))

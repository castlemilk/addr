"""Small, development-only land-use heads and a separate mapped school context layer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from ...scene_experiment import digest
from ...scene_training import atomic_json
from ...structure_kinds_model import SoftmaxHead
from ...training.hires_teacher import lonlat_to_mga55
from .cases import CLASSES, HERE

REGISTER = HERE / "victorian-schools-2018.json"
SCHOOL_SOURCE = "https://discover.data.vic.gov.au/dataset/school-locations-time-series/resource/97e6c7df-a9ec-4593-a73e-940d57c51c53"


def freeze_schools(path, out):
    data = json.loads(path.read_text())["result"]
    if data["total"] != len(data["records"]):
        raise ValueError("Incomplete 2018 school register")
    rows = []
    for row in data["records"]:
        if row["School_Status"] != "O":
            continue
        lon, lat = float(row["X"]), float(row["Y"])
        if 144.86 <= lon <= 145.02 and -37.88 <= lat <= -37.75:
            rows.append({"school_no": row["School_No"], "lonlat": [lon, lat]})
    atomic_json(
        out,
        {
            "source": SCHOOL_SOURCE,
            "source_sha256": digest(path),
            "bounds": [144.86, -37.88, 145.02, -37.75],
            "records": sorted(rows, key=lambda r: r["school_no"]),
        },
    )


def prepare_head(features, labels):
    shape = np.asarray([f["shape"] for f in features])
    visual = np.asarray([f["roof"] + f["context"] for f in features])
    mean = visual.mean(axis=0)
    _, _, vectors = np.linalg.svd(visual - mean, full_matrices=False)
    basis = vectors[:6]
    X = np.column_stack([shape, (visual - mean) @ basis.T])
    return {
        "shape": SoftmaxHead(CLASSES, l2=10).fit(shape, labels).to_json(),
        "visual": SoftmaxHead(CLASSES, l2=10).fit(X, labels).to_json(),
        "mean": mean.tolist(),
        "basis": basis.tolist(),
    }


def school_points(register):
    return [Point(lonlat_to_mga55(*row["lonlat"])) for row in register["records"]]


def predict(head, features, polygon, schools, context=None):
    if features is None or polygon is None:
        return dict.fromkeys(
            ("shape", "visual", "mapped", "city_map", "combined", "school_distance_m")
        )
    shape_values = np.asarray(features["shape"])
    look = (np.asarray(features["roof"] + features["context"]) - head["mean"]) @ np.asarray(
        head["basis"]
    ).T
    result = {}
    for name, values in (("shape", shape_values), ("visual", np.r_[shape_values, look])):
        model = SoftmaxHead.from_json(head[name])
        probabilities = model.predict_proba(values[None, :])[0]
        result[name] = model.classes[probabilities.argmax()]
    combined = result["visual"]
    result["city_map"] = None
    if context:
        prior = context["probabilities"]
        result["city_map"] = max(prior, key=prior.get)
        # Equal weight in log space. A class absent from the city fit gets a neutral prior.
        combined = max(
            CLASSES, key=lambda k: probabilities[CLASSES.index(k)] * prior.get(k, 1 / len(CLASSES))
        )
    distance = min((p.distance(polygon) for p in schools), default=float("inf"))
    # Only a register point within ten metres of this detected building can override the aerial head.
    result.update(
        mapped="school" if distance <= 10 else result["visual"],
        combined="school" if distance <= 10 else combined,
        school_distance_m=round(distance, 2) if np.isfinite(distance) else None,
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Freeze the central Melbourne subset of the Victorian school register."
    )
    cli.add_argument("register", type=Path)
    cli.add_argument("--out", type=Path, default=REGISTER)
    args = cli.parse_args()
    freeze_schools(args.register, args.out)

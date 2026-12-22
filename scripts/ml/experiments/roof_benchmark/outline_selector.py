"""Learn which roof mask to use when prompts and camera scales disagree."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import translate
from shapely.geometry import shape
from shapely.ops import transform

from ...scene_experiment import digest
from ...scene_training import atomic_json
from ...training.hires_teacher import lonlat_to_mga55
from .cases import GSD, MANIFEST, ROOT, SIZE
from .score import outline_iou
from .surface import pixel_geometry

FEATURES = (
    "confidence",
    "pin_distance_m",
    "log_area_m2",
    "rectangularity",
    "solidity",
    "cross_scale_agreement",
    "peer_coverage",
    "relative_log_area",
    "edge_contrast",
    "whole_site",
    "roof_prompt",
)
METHODS = ("cross_scale", "covering_extent", "ridge_1", "ridge_8")


def load(path):
    return json.loads(path.read_bytes())


def signals(whole, zoom, grad):
    entries = {name: whole.get(name) for name in ("roof", "building")}
    entries.update({"crop_" + name: obj for name, obj in zoom.items()})
    entries = {k: v for k, v in entries.items() if v and not v["clipped"]}
    polys = {k: shape(v["geometry"]) for k, v in entries.items()}
    rows = {}
    for k, poly in polys.items():
        peers = [(j, p) for j, p in polys.items() if k != j]
        agreement = [
            outline_iou(poly, p) for j, p in peers if j.startswith("crop_") != k.startswith("crop_")
        ]
        coverage = [p.intersection(poly).area / p.area for _, p in peers]
        mask = np.zeros(grad.shape, dtype=np.uint8)
        rings = [np.rint(r.coords).astype(np.int32) for r in [poly.exterior, *poly.interiors]]
        cv2.polylines(mask, rings, True, 1, 3)
        edge = grad[mask.astype(bool)]
        width, height = cv2.minAreaRect(np.asarray(poly.exterior.coords, np.float32))[1]
        rows[k] = [
            entries[k]["score"],
            entries[k]["distance_m"],
            math.log(poly.area * GSD**2),
            poly.area / max(1, width * height),
            poly.area / poly.convex_hull.area,
            max(agreement, default=0),
            float(np.mean(coverage)) if coverage else 0,
            math.log(poly.area / np.median([p.area for p in polys.values()])),
            float(np.median(edge)) if edge.size else 0,
            float(not k.startswith("crop_")),
            float(k.endswith("roof")),
        ]
    return rows, polys


def read_site(case, root):
    key = case["id"]
    det, crop = (load(root / folder / (key + ".json")) for folder in ("detections", "crop"))
    img = root / "chips" / (key + ".png")
    if (
        det["id"] != key
        or crop["id"] != key
        or digest(img) != det["source_sha256"]
        or crop["source_sha256"] != det["source_sha256"]
    ):
        raise ValueError("Misaligned roof proposals or image for " + key)
    with Image.open(img) as im:
        gray = np.asarray(im.convert("L"))
    gx, gy = (cv2.Sobel(gray, cv2.CV_32F, x, y) for x, y in ((1, 0), (0, 1)))
    features, polys = signals(det["predictions"], crop["crop"], cv2.magnitude(gx, gy))
    # The evaluator alone opens the council reference. No reference geometry or use enters the features.
    x, y = case["anchor_mga55"]
    wall = pixel_geometry(
        translate(transform(lonlat_to_mga55, shape(case["wall_geometry"])), -x, -y), SIZE, GSD
    )
    fallback = crop["selected"]
    quality = {name: outline_iou(p, wall) for name, p in polys.items()}
    quality["incumbent"] = outline_iou(shape(fallback["geometry"]) if fallback else None, wall)
    return {
        "id": key,
        "group": case["group"],
        "use": case["use"],
        "split": case["split"],
        "features": features,
        "quality": quality,
        "incumbent": crop["decision"],
        "source_sha256": det["source_sha256"],
    }


def fit(sites, penalty):
    differences, targets, weights = [], [], []
    for s in sites:
        pairs = list(itertools.combinations(s["features"], 2))
        for a, b in pairs:
            differences.append(np.subtract(s["features"][a], s["features"][b]))
            targets.append(s["quality"][a] - s["quality"][b])
            weights.append(1 / len(pairs))
    if not differences:
        raise ValueError("The development sites contain no competing roof masks")
    X, y, w = np.array(differences), np.array(targets), np.array(weights)
    scale = np.sqrt(np.average(X**2, axis=0, weights=w))
    scale[scale < 1e-6] = 1
    X /= scale
    coef = np.linalg.solve(X.T @ (w[:, None] * X) + penalty * np.eye(X.shape[1]), X.T @ (y * w))
    return (coef / scale).tolist()


def choose(features, method, weights=None):
    if method == "cross_scale" or not features:
        return "incumbent"
    if method == "covering_extent":
        # Reward an outline that covers the masks from other views while staying close to the pin.
        return max(
            features,
            key=lambda k: (
                features[k][6] + 0.2 * features[k][5] + 0.1 * features[k][0] - 0.07 * features[k][1]
            ),
        )
    return max(features, key=lambda k: np.dot(features[k], weights))


def metrics(values):
    a = np.asarray(values)
    return {
        "sites": len(values),
        "mean_iou": round(float(a.mean()), 4),
        "matched_50": int((a >= 0.5).sum()),
        "matched_75": int((a >= 0.75).sum()),
    }


def evaluate(sites, method, weights=None):
    return [s["quality"][choose(s["features"], method, weights)] for s in sites]


def training_scores(dev):
    scores = {method: [] for method in METHODS}
    for group in sorted({s["group"] for s in dev}):
        train = [s for s in dev if s["group"] != group]
        valid = [s for s in dev if s["group"] == group]
        for method in METHODS:
            weights = (
                fit(train, int(method.rsplit("_", 1)[1])) if method.startswith("ridge_") else None
            )
            scores[method].extend(evaluate(valid, method, weights))
    return {k: metrics(v) for k, v in scores.items()}


def run(root, manifest, out):
    cases = load(manifest)["cases"]
    dev = [read_site(c, root) for c in cases if c["split"] == "development"]
    held = [c for c in cases if c["split"] == "test"]
    groups = {s["group"] for s in dev}
    if groups & {c["group"] for c in held} or {s["id"] for s in dev} & {c["id"] for c in held}:
        raise ValueError("The regression and development sets overlap")
    cv = training_scores(dev)
    eligible = [k for k in METHODS if cv[k]["matched_50"] >= cv["cross_scale"]["matched_50"]]
    chosen = max(eligible, key=lambda k: cv[k]["mean_iou"])
    weights = fit(dev, int(chosen.rsplit("_", 1)[1])) if chosen.startswith("ridge_") else None
    test = [read_site(c, root) for c in held]
    rows = []
    for s in test:
        key = choose(s["features"], chosen, weights)
        rows.append(
            {k: s[k] for k in ("id", "group", "use", "incumbent", "source_sha256")}
            | {
                "selection": s["incumbent"] if key == "incumbent" else key,
                "before": s["quality"]["incumbent"],
                "after": s["quality"][key],
            }
        )
    changed = {r["group"]: [] for r in rows}
    for r in rows:
        changed[r["group"]].append(r["after"] - r["before"])
    rng = np.random.default_rng(20261120)
    blocks = list(changed.values())
    samples = [
        np.mean([v for j in sample for v in blocks[j]])
        for sample in rng.integers(len(blocks), size=(3000, len(blocks)))
    ]
    by_use = {
        k: {m: metrics([r[m] for r in rows if r["use"] == k]) for m in ("before", "after")}
        for k in sorted({r["use"] for r in rows})
    }
    report = {
        "manifest_sha256": digest(manifest),
        "implementation_sha256": digest(Path(__file__)),
        "development_groups": len(groups),
        "development_sites": [s["id"] for s in dev],
        "development_group_cv": cv,
        "selected_method": chosen,
        "features": FEATURES,
        "weights": weights,
        "regression_groups": len(blocks),
        "regression": {k: metrics([r[k] for r in rows]) for k in ("before", "after")},
        "paired_mean_delta_interval_95": np.quantile(samples, [0.025, 0.975]).round(4).tolist(),
        "by_use": by_use,
        "rows": rows,
    }
    atomic_json(out, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "development_group_cv",
                    "selected_method",
                    "regression",
                    "paired_mean_delta_interval_95",
                    "by_use",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--out", type=Path, default=ROOT / "outline-selector.json")
    args = cli.parse_args()
    run(args.root, args.manifest, args.out)

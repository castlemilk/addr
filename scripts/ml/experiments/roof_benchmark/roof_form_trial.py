"""Fit a roof-family proposal from neighbouring labelled roofs in development imagery."""

from __future__ import annotations

import argparse
import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import translate
from shapely.geometry import shape
from shapely.ops import transform, unary_union

from ...scene_batch import signature
from ...scene_experiment import digest
from ...scene_training import atomic_json
from ...structure_kinds_model import SoftmaxHead
from ...training.hires_teacher import lonlat_to_mga55, mga55_to_lonlat
from .cases import GSD, MANIFEST, ROOT, SIZE
from .surface import pixel_geometry

FAMILIES = ("flat", "gabled", "hipped")
COUNCIL = {"Flat": "flat", "Hip": "hipped", "Gable": "gabled"}
NEIGHBOURS = MANIFEST.with_name("roof-form-neighbours-2018.json")


def read(path):
    return json.loads(path.read_bytes())


def features(image, p):
    """Measure native roof pixels in the interior, preserving the courtyard mask."""
    x0, y0 = np.maximum(0, np.floor(p.bounds[:2]).astype(int) - 1)
    x1, y1 = np.minimum(image.shape[:2][::-1], np.ceil(p.bounds[2:]).astype(int) + 2)
    cut = image[y0:y1, x0:x1]
    if min(cut.shape[:2]) < 8:
        return None
    mask = np.zeros(cut.shape[:2], np.uint8)
    for i, ring in enumerate((p.exterior, *p.interiors)):
        pts = np.asarray(ring.coords) - [x0, y0]
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], int(i == 0))
    interior = cv2.erode(
        mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    if interior.sum() < 64:
        return None
    lab = cv2.cvtColor(cut, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    samples = light[interior]
    rectangle = cv2.minAreaRect(np.asarray(p.exterior.coords, np.float32))
    w, h = rectangle[1]
    output = [
        np.log(p.area * GSD**2),
        np.log(max(w, h) / max(1, min(w, h))),
        p.area / max(1, w * h),
        p.area / p.convex_hull.area,
        float(bool(p.interiors)),
    ]
    output.extend(np.percentile(samples, [10, 50, 90]))
    output.extend(np.std(lab[interior], axis=0))
    for sigma in (1.0, 5.0):
        blurred = cv2.GaussianBlur(light, (0, 0), sigma)
        dx, dy = (cv2.Sobel(blurred, cv2.CV_32F, a, b)[interior] for a, b in ((1, 0), (0, 1)))
        mag = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx)
        output.extend(np.percentile(mag, [50, 85]))
        for n in (2, 4):
            output.append(abs(np.sum(mag * np.exp(1j * n * angle))) / max(1, mag.sum()))
    # Broad tonal changes between roof halves are often visible on pitched roofs.
    yy, xx = np.where(interior)
    contrasts = []
    for angle in rectangle[2] + np.arange(0, 180, 45):
        t = xx * np.cos(np.deg2rad(angle)) + yy * np.sin(np.deg2rad(angle))
        lo, hi = np.quantile(t, [0.35, 0.65])
        contrasts.append(abs(np.median(samples[t <= lo]) - np.median(samples[t >= hi])))
    output.extend(sorted(contrasts))
    return np.asarray(output)


def neighbouring_examples(cases, source, root):
    held_groups = {c["group"] for c in cases if c["split"] == "test"}
    targets = {c["property_id"] for c in cases}
    structures = defaultdict(list)
    for r in source:
        if (
            r["footprint_type"] == "Structure"
            and r["geo_shape"]
            and r["geo_point_2d"]
            and r["structure_id"]
            and r["property_id"]
            and r["property_id"] not in targets
        ):
            structures[(r["property_id"], r["structure_id"])].append(r)
    singles = []
    for (prop, sid), tiers in structures.items():
        forms = {t["roof_type"] for t in tiers}
        if len(forms) == 1 and next(iter(forms)) in COUNCIL:
            point = tiers[0]["geo_point_2d"]
            singles.append(
                (prop, sid, point["lon"], point["lat"], COUNCIL[tiers[0]["roof_type"]], tiers)
            )
    samples = []
    seen = set()
    for case in cases:
        if case["split"] != "development":
            continue
        east, north = case["anchor_mga55"]
        lon, lat = mga55_to_lonlat(east, north)
        image = source_image(root, case["id"])
        for prop, sid, x, y, label, tiers in singles:
            if sid in seen or abs(x - lon) > 0.001 or abs(y - lat) > 0.0008:
                continue
            pieces = [shape(t["geo_shape"]["geometry"]) for t in tiers]
            if not all(p.is_valid for p in pieces):
                continue
            world = transform(lonlat_to_mga55, unary_union(pieces))
            if world.geom_type != "Polygon" or not world.is_valid or world.area < 30:
                continue
            # Exclude any structure touching a regression cell even when it lies across a chip edge.
            lo_x, lo_y, hi_x, hi_y = np.floor(np.array(world.bounds) / 550).astype(int)
            cells = {f"{ix}-{iy}" for ix in range(lo_x, hi_x + 1) for iy in range(lo_y, hi_y + 1)}
            if cells & held_groups:
                continue
            p = pixel_geometry(translate(world, -east, -north), SIZE, GSD)
            bounds = p.bounds
            if min(bounds[:2]) < 5 or max(bounds[2:]) > SIZE - 5:
                continue
            f = features(image, p)
            if f is not None:
                samples.append(
                    {
                        "id": sid,
                        "property": prop,
                        "group": case["group"],
                        "chip": case["id"],
                        "family": label,
                        "x": f,
                    }
                )
                seen.add(sid)
    return samples


def source_image(root, key):
    path = root / "chips" / (key + ".png")
    if digest(path) != read(root / "detections" / (key + ".json"))["source_sha256"]:
        raise ValueError("Photograph changed for " + key)
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def target(case, root):
    key = case["id"]
    raw = read(root / "detections" / (key + ".json"))
    mask = raw["predictions"]["dual_prompt"]
    f = features(source_image(root, key), shape(mask["geometry"])) if mask else None
    return {
        "id": key,
        "group": case["group"],
        "x": f,
        "family": COUNCIL[case["roof_types"][0]],
        "original": read(root / "structure" / (key + ".json"))["rgb"].get("family"),
    }


def score(rows, method):
    table = {
        k: dict(Counter(r[method] or "unclassified" for r in rows if r["family"] == k))
        for k in FAMILIES
    }
    f1 = []
    for k in FAMILIES:
        correct = table[k].get(k, 0)
        count = sum(table[k].values()) + sum(t.get(k, 0) for t in table.values())
        f1.append(2 * correct / count if count else 0)
    return {
        "correct": sum(r[method] == r["family"] for r in rows),
        "total": len(rows),
        "classified": sum(r[method] is not None for r in rows),
        "macro_f1": round(float(np.mean(f1)), 3),
        "confusion": table,
    }


def run(root, manifest, out, neighbours=NEIGHBOURS, freeze=False):
    frozen = read(manifest)
    cases = frozen["cases"]
    if {c["group"] for c in cases if c["split"] == "development"} & {
        c["group"] for c in cases if c["split"] == "test"
    }:
        raise ValueError("Repeated geographic group across splits")
    dev_chips = {
        c["id"]: digest(root / "chips" / (c["id"] + ".png"))
        for c in cases
        if c["split"] == "development"
    }
    binding = {
        "manifest": digest(manifest),
        "footprints": frozen["source_sha256"]["footprints"],
        "dev_chips": dev_chips,
        "feature_recipe": signature(
            [
                inspect.getsource(features),
                inspect.getsource(neighbouring_examples),
                GSD,
                SIZE,
                COUNCIL,
            ]
        ),
    }
    if freeze:
        source = root / "source/footprints.json"
        if digest(source) != binding["footprints"]:
            raise ValueError("Council footprint export changed")
        examples = neighbouring_examples(cases, read(source), root)
        atomic_json(
            neighbours,
            {
                "binding": binding,
                "licence": frozen["licence"],
                "examples": [{**r, "x": r["x"].round(7).tolist()} for r in examples],
            },
        )
    pool = read(neighbours)
    if pool["binding"] != binding:
        raise ValueError(
            "Development imagery or feature recipe changed. Rebuild with --freeze-neighbours."
        )
    training = list(pool["examples"])
    eligible = [c for c in cases if len(c["roof_types"]) == 1 and c["roof_types"][0] in COUNCIL]
    development = [target(c, root) for c in eligible if c["split"] == "development"]
    training += [r for r in development if r["x"] is not None]
    X = np.stack([r["x"] for r in training])
    y = [r["family"] for r in training]
    majority = Counter(y).most_common(1)[0][0]
    # Both diagnostic heads and the penalty are fixed before opening the regression labels.
    heads = {
        k: SoftmaxHead(FAMILIES, l2=12).fit(X[:, :n], y)
        for k, n in (("shape", 5), ("aerial", X.shape[1]))
    }
    rows = []
    for c in eligible:
        if c["split"] != "test":
            continue
        sample = target(c, root)
        x = sample.pop("x")
        row = {**sample, "majority": majority}
        for k, head in heads.items():
            row[k] = (
                None
                if x is None
                else FAMILIES[int(np.argmax(head.predict_proba(x[: len(head.mean)][None, :])))]
            )
        rows.append(row)
    result = {
        "manifest_sha256": digest(manifest),
        "implementation_sha256": digest(Path(__file__)),
        "neighbour_features_sha256": digest(neighbours),
        "training_counts": dict(Counter(y)),
        "development_groups": len({r["group"] for r in training}),
        "development_targets": len(training) - sum("chip" in s for s in training),
        "neighbours": [{k: v for k, v in s.items() if k != "x"} for s in training if "chip" in s],
        "development_ids": [r["id"] for r in development if r["x"] is not None],
        "models": {k: h.to_json() for k, h in heads.items()},
        "rows": rows,
        "regression": {k: score(rows, k) for k in ("original", "majority", "shape", "aerial")},
    }
    atomic_json(out, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "training_counts",
                    "development_groups",
                    "development_targets",
                    "regression",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=ROOT / "roof-form-trial.json")
    parser.add_argument("--neighbours", type=Path, default=NEIGHBOURS)
    parser.add_argument(
        "--freeze-neighbours",
        action="store_true",
        help="Regenerate the development features from the frozen council export",
    )
    args = parser.parse_args()
    run(args.root, args.manifest, args.out, args.neighbours, args.freeze_neighbours)

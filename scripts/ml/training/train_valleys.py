"""Prepare survey/optical examples, fit the valley head on train, choose operating points on validation.

Pass --stage prepare, fit and test in that order. The fit stage does not load test rows.
Source filenames in the work directory match bern-2021-valley-sources.json.
"""

import argparse
import ast
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import fold_retrace as base
from .. import fold_valleys as model
from ..scene_training import atomic_json
from . import swiss_valley_labels as swiss
from . import train_fold_retrace as nz

BASE_SHA256 = "2a484d6d4b7ceb4de25d11c89d3037962489474ae4e84b5e13e124a9769daef0"


def register_eaves(photo, outline, gsd):
    """A terrain orthophoto can displace a raised roof. Register on the outer eave only.

    Fit a bounded translation on alternating eave samples. Both halves must agree.
    No internal roof line, label, model prediction or height enters registration.
    """
    v = np.asarray(outline.simplify(0.20 / gsd).exterior.coords)
    rim, normals, halves = [], [], []
    for a, b in zip(v[:-1], v[1:], strict=True):
        d = b - a
        n = int(np.linalg.norm(d) * gsd / 0.6)
        if n < 3:
            continue
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        rim.extend(a + (np.arange(n) + 0.5)[:, None] / n * d)
        normals.extend([normal] * n)
        halves.extend((np.arange(n) // 3) % 2)
    if len(rim) < 15 or not any(halves):
        return np.zeros(2)
    rim, normals, halves = np.asarray(rim), np.asarray(normals), np.asarray(halves, bool)
    pad = int(np.ceil(3.7 / gsd))
    low = np.maximum(np.floor(rim.min(axis=0)).astype(int) - pad, 0)
    high = np.minimum(np.ceil(rim.max(axis=0)).astype(int) + pad, photo.size)
    gray = np.asarray(photo.crop((*low, *high)).convert("L"), np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.75)
    gx, gy = (cv2.Sobel(gray, cv2.CV_32F, dx, dy, ksize=3) / 8 for dx, dy in ((1, 0), (0, 1)))
    offsets = np.arange(-3.0, 3.01, 0.30) / gsd
    shifts = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    at = (rim[None] - low + shifts[:, None]).astype(np.float32)
    gradient = sum(
        cv2.remap(g, at[:, :, 0], at[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        * normals[None, :, i]
        for i, g in enumerate((gx, gy))
    )
    response = np.minimum(abs(gradient), 35)
    penalty = 0.45 * gsd * np.linalg.norm(shifts, axis=1)
    score = np.vstack([response[:, part].mean(axis=1) - penalty for part in (~halves, halves)])
    best = score.mean(axis=0).argmax()
    zero = np.linalg.norm(shifts, axis=1).argmin()
    if (
        np.all(score[:, best] > score[:, zero] + 0.65)
        and np.linalg.norm(shifts[score[0].argmax()] - shifts[score[1].argmax()]) * gsd <= 0.95
    ):
        return shifts[best]
    return np.zeros(2)


def swiss_tile(job):
    name, spec, folder, cache = job
    output = cache / (name + ".npz")
    if output.exists():
        return name, spec["split"]
    cv2.setNumThreads(1)
    path = folder / (name + ".tif")
    swiss.verify(path, spec)
    key = np.array(list(map(int, name.split("-")))) * 1000
    size = 4238
    gsd = 1000 / size
    with rasterio.open(path) as src:
        if (
            src.crs.to_epsg() != 2056
            or src.res != (0.1, 0.1)
            or not np.allclose(tuple(src.bounds), (*key, *(key + 1000)), rtol=0, atol=0.01)
        ):
            raise ValueError("Unexpected SwissIMAGE registration")
        rgb = src.read((1, 2, 3), out_shape=(3, size, size), resampling=Resampling.average)
    photo = Image.fromarray(np.moveaxis(rgb, 0, 2))
    buildings = json.loads((folder / (name + ".roofs.json")).read_bytes())
    rows, labels, ids, native = [], [], [], []
    for ident, raw in buildings:
        tri = np.asarray(raw)
        outline = unary_union([Polygon(t[:, :2]) for t in tri])
        if outline.geom_type != "Polygon" or not outline.is_valid or not 35 <= outline.area <= 1600:
            continue
        poly = affine_transform(outline, [1 / gsd, 0, 0, -1 / gsd, -0.5, size - 0.5])
        shift = register_eaves(photo, poly, gsd)
        poly = translate(poly, xoff=shift[0], yoff=shift[1])
        points, x, original = model.candidates(photo, poly, gsd)
        if not len(points):
            continue
        world = (points - shift + 0.5) * gsd
        world[:, :, 1] = 1000 - world[:, :, 1]
        y = swiss.classify(world, tri)
        ok = y >= 0
        if not ok.any():
            continue
        rows.append(model.features(photo, poly, gsd, points, x)[ok])
        labels.extend(y[ok])
        ids.extend([ident] * ok.sum())
        native.extend((np.arange(len(points)) < original)[ok])
    nz.save_arrays(
        output,
        x=np.concatenate(rows),
        y=np.asarray(labels),
        building=np.array(ids),
        native=np.array(native),
    )
    return name, spec["split"]


def groups(folder):
    sources = json.loads(swiss.MANIFEST.read_bytes())
    # Invalidate optical and teacher caches when their definitions or source manifests change.
    digest = hashlib.sha256(swiss.MANIFEST.read_bytes())
    # Hash the actual feature/teacher functions. Viewer-only changes and formatting do not
    # invalidate observations, and a changed frozen base cannot silently alter prior features.
    functions = {
        model: {"OFFSETS", "CONTEXT", "FEATURES", "candidates", "features", "_corner_context"},
        base: {
            "FEATURES",
            "extract",
            "_merge",
            "_corners",
            "_directions",
            "_redundant",
            "probabilities",
        },
        nz: {"SIZE", "SEED", "height_grid", "height_labels", "prepare_window", "jobs_for"},
        swiss: {"partition", "roof_heights", "classify"},
    }
    for module, names in functions.items():
        for node in ast.parse(Path(module.__file__).read_text()).body:
            name = getattr(node, "name", "") or (
                node.targets[0].id
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                else ""
            )
            if name in names:
                digest.update(ast.dump(node).encode())
    digest.update(BASE_SHA256.encode())
    for asset in (
        nz.IMAGERY / "provenance.json",
        nz.IMAGERY / "outlines/manifest.json",
        nz.ELEVATION / "catalog.json",
    ):
        digest.update(asset.read_bytes())
    # Only portions used to generate observations belong in the preparation identity.
    for node in ast.parse(Path(__file__).read_text()).body:
        if getattr(node, "name", "") in ("swiss_tile", "register_eaves"):
            digest.update(ast.dump(node).encode())
    cache = folder / ("features-" + digest.hexdigest()[:16])
    cache.mkdir(exist_ok=True, parents=True)
    swiss_jobs = [(key, spec, folder, cache) for key, spec in sources["tiles"].items()]
    nz_jobs = nz.jobs_for(cache, 55)
    jobs = [(k, spec["split"], "Bern") for k, spec, _, _ in swiss_jobs] + [
        (k, split, "Christchurch") for k, split, _, _ in nz_jobs
    ]
    return cache, swiss_jobs, nz_jobs, jobs


def load(jobs, cache, split):
    result = {}
    for region in ("Bern", "Christchurch"):
        x, y, native, buildings, original_buildings, keys = [], [], [], set(), set(), []
        for name, s, place in jobs:
            if (s, place) != (split, region):
                continue
            with np.load(cache / (name + ".npz"), allow_pickle=False) as src:
                x.append(src["x"])
                y.append(src["y"] if region == "Bern" else (src["y"] == 3).astype(int))
                native.append(src["native"])
                buildings.update(src["building"].tolist())
                original_buildings.update(src["building"][src["native"]].tolist())
                keys.append(name)
        result[region] = (
            np.concatenate(x),
            np.concatenate(y),
            np.concatenate(native),
            {"roofs": len(buildings), "nativeRoofs": len(original_buildings), "tiles": keys},
        )
    return result


def confusion(pred, y):
    return {
        "matched": int(np.sum(pred & (y == 1))),
        "missed": int(np.sum(~pred & (y == 1))),
        "falsePositives": int(np.sum(pred & (y != 1))),
        "stepsCalledValleys": int(np.sum(pred & (y == 2))),
    }


def baseline(x):
    p, _ = base._checkpoint()
    scores = base.probabilities(x[:, : len(base.FEATURES)], p)
    return (scores.argmax(axis=1) == 3) & (scores[:, 3] >= p["thresholds"][3])


def evaluate(data, p):
    out = {}
    for region, (x, y, native, meta) in data.items():
        old = baseline(x) & native
        vals = base.probabilities(x, p)[:, 1]
        counts = {key: int((y == i).sum()) for i, key in enumerate(("other", "valley", "step"))}
        out[region] = {**meta, "reference": counts}
        for label, use in (
            ("sameCandidates", native),
            ("includingFineCandidates", np.ones(len(y), bool)),
        ):
            out[region][label] = {
                "candidates": int(use.sum()),
                "before": confusion(old[use], y[use]),
                "after": confusion(vals[use] >= p["thresholds"][0], y[use]),
                "reviewOperatingPoint": confusion(vals[use] >= p["thresholds"][1], y[use]),
            }
    return out


def fit(train, val, path):
    import torch
    from torch import nn

    torch.manual_seed(nz.SEED)
    torch.set_num_threads(3)
    x = np.concatenate([v[0] for v in train.values()])
    y = np.concatenate([v[1] for v in train.values()])
    # Equal weight per country; boost the minority seams and real surveyed step negatives.
    importance = np.concatenate(
        [np.full(len(v[1]), len(x) / (2 * len(v[1]))) for v in train.values()]
    ) * np.choose(y, [1.0, 3.0, 3.0])
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.015)
    tx = torch.tensor((x - mean) / scale)
    ty, weights = torch.tensor(y), torch.tensor(importance, dtype=torch.float32)
    valid = [(torch.tensor((v[0] - mean) / scale), torch.tensor(v[1])) for v in val.values()]
    net = nn.Sequential(
        nn.Linear(len(mean), 72), nn.ReLU(), nn.Linear(72, 32), nn.ReLU(), nn.Linear(32, 3)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.006)
    best = -1
    for epoch in range(60):
        for batch in torch.randperm(len(y)).split(384):
            loss = (
                nn.functional.cross_entropy(net(tx[batch]), ty[batch], reduction="none")
                * weights[batch]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            # Average precision on both validation geographies. No test or local human lines are used here.
            aps = []
            for vx, vy in valid:
                order = net(vx).softmax(dim=1)[:, 1].argsort(descending=True)
                truth = vy[order] == 1
                aps.append(
                    float(
                        ((truth.cumsum(0) / torch.arange(1, len(vy) + 1)) * truth).sum()
                        / truth.sum()
                    )
                )
            quality = np.mean(aps)
        if quality > best:
            best, selected = quality, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - selected >= 10:
            break
    net.load_state_dict(best_state)
    p = {
        "features": np.array(model.FEATURES),
        "classes": np.array(["other", "valley", "step"]),
        "mean": mean,
        "scale": scale,
    }
    for i, layer in enumerate((net[0], net[2], net[4])):
        p[f"w{i}"] = layer.weight.detach().numpy().T
        p[f"b{i}"] = layer.bias.detach().numpy()
    # A common cut must improve the previous validation trade-off. A densely built urban
    # tile has a very different valley prevalence, so compare false alarms per roof there.
    curves = {}
    for region, (x, y, _, _) in val.items():
        curves[region] = (base.probabilities(x, p)[:, 1], y)
    nz_score, nz_y = curves["Christchurch"]
    ch_score, ch_y = curves["Bern"]
    ch_x, _, ch_native, ch_meta = val["Bern"]
    old_ch = confusion(baseline(ch_x) & ch_native, ch_y)
    nz_x, _, nz_native, _ = val["Christchurch"]
    old_nz = confusion(baseline(nz_x) & nz_native, nz_y)
    thresholds = []
    for precision_floor, extra_per_roof, false_step_rate in (
        (0.70, 0.01, 0.004),
        (0.45, 0.15, 0.03),
    ):
        feasible = []
        for cut in np.arange(0.05, 0.999, 0.0025):
            north = confusion(ch_score >= cut, ch_y)
            south = confusion(nz_score >= cut, nz_y)
            nz_precision = south["matched"] / max(1, south["matched"] + south["falsePositives"])
            if (
                min(north["matched"], south["matched"]) >= 5
                and nz_precision >= precision_floor
                and north["falsePositives"]
                <= old_ch["falsePositives"] + extra_per_roof * ch_meta["roofs"]
                and north["stepsCalledValleys"] <= false_step_rate * (ch_y == 2).sum()
                and south["falsePositives"]
                <= old_nz["falsePositives"] + extra_per_roof * val["Christchurch"][3]["roofs"]
            ):
                feasible.append(cut)
        if not feasible:
            raise ValueError(f"No validated operating point for precision {precision_floor}")
        thresholds.append(round(float(min(feasible)), 4))
    p["thresholds"] = np.asarray(thresholds)
    digest = nz.save_arrays(path, **p)
    return {
        "selectionRule": "Validation only. Published and review NZ precision floors 70% and 45%, incremental false alarms per validation roof <=0.01 and <=0.15 in both countries, Bern step false-positive rate <=0.4% and <=3%.",
        "checkpointSha256": digest,
        "baseCheckpointSha256": BASE_SHA256,
        "selectedEpoch": selected + 1,
        "validationAveragePrecision": float(best),
        "thresholds": thresholds,
        "seed": nz.SEED,
        "training": {
            k: {**v[3], "labels": np.bincount(v[1], minlength=3).tolist()} for k, v in train.items()
        },
        "validation": evaluate(val, p),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fetch", "prepare", "fit", "test"), required=True)
    parser.add_argument("--folder", type=Path, default=Path(".run/valleys-v2"))
    parser.add_argument("--weights", type=Path, default=model.WEIGHTS)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if base._checkpoint()[1] != BASE_SHA256:
        raise ValueError("Frozen v1 baseline checkpoint changed")
    if args.stage == "fetch":
        swiss.sources(args.folder, fetch=True)
        return
    cache, sj, nj, jobs = groups(args.folder)
    if args.stage == "prepare":
        swiss.sources(args.folder)
        swiss.ensure_partitions(args.folder)
        source = hashlib.sha256()
        for file in sorted((nz.IMAGERY / "windows").glob("*.json")):
            source.update(file.read_bytes())
        for file in (nz.IMAGERY / "outlines/manifest.json", nz.ELEVATION / "catalog.json"):
            source.update(file.read_bytes())
        if (
            source.hexdigest()
            != json.loads(base.WEIGHTS.with_suffix(".json").read_bytes())["sourceDigest"]
        ):
            raise ValueError("Christchurch source windows differ from the original benchmark")
        catalog = json.loads((nz.ELEVATION / "catalog.json").read_bytes())
        for layer in ("dsm", "dem"):
            for name, spec in catalog["layers"][layer]["tiles"].items():
                swiss.verify(
                    nz.ELEVATION / layer / (name + ".tiff"), {"sha256": spec["expected_sha256"]}
                )
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            from concurrent.futures import as_completed

            futures = [pool.submit(swiss_tile, j) for j in sj] + [
                pool.submit(partial(nz.prepare_window, valley_context=True), j) for j in nj
            ]
            for i, f in enumerate(as_completed(futures), 1):
                name, _ = f.result()
                if i % 10 == 0 or "-" in name:
                    print(f"{i}/{len(jobs)} prepared {name}", flush=True)
    elif args.stage == "fit":
        report = fit(load(jobs, cache, "train"), load(jobs, cache, "val"), args.weights)
        report["sourceManifestSha256"] = hashlib.sha256(swiss.MANIFEST.read_bytes()).hexdigest()
        report["featureCache"] = cache.name
        atomic_json(args.weights.with_suffix(".json"), report)
        print("Frozen", report["checkpointSha256"], report["thresholds"], flush=True)
    else:
        with np.load(args.weights, allow_pickle=False) as f:
            p = dict(f)
        report = json.loads(args.weights.with_suffix(".json").read_bytes())
        if (
            hashlib.sha256(args.weights.read_bytes()).hexdigest() != report["checkpointSha256"]
            or report["featureCache"] != cache.name
        ):
            raise ValueError("Evaluation inputs differ from the frozen fit")
        report["test"] = evaluate(load(jobs, cache, "test"), p)
        atomic_json(args.weights.with_suffix(".json"), report)
        print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()

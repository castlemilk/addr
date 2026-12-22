"""Fit a two-dimensional visible-fold classifier with co-registered LINZ height supervision.

From the repository root run scripts/ml/training/.venv/bin/python -m scripts.ml.training.train_fold_retrace.
The scene predictor consumes only an RGB aerial, its footprint and its scale.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates
from shapely.affinity import affine_transform
from shapely.geometry import box, shape

from .. import fold_retrace as model
from ..scene_training import atomic_text
from . import hires_teacher
from .distill_dataset import assign_splits

IMAGERY = Path("data/imagery/linz-chc-2025-0075")
ELEVATION = Path("data/elevation/linz-chc-1m/christchurch_2024-2025")
SEED = 4117
SPLITS = ("train", "val", "test")
SIZE = 1152


def save_arrays(path, **arrays):
    # The scene server can be reading the previous checkpoint during a training run.
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as scratch:
        temp = Path(scratch.name)
    try:
        np.savez_compressed(temp, **arrays)
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.chmod(0o644)
        temp.replace(path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def height_grid(folder, bounds):
    left, bottom, right, top = bounds
    frame = np.full((top - bottom, right - left), np.nan, np.float32)
    for file in sorted(folder.glob("*.tiff")):
        with rasterio.open(file) as ds:
            if ds.res != (1.0, 1.0) or ds.crs.to_epsg() != 2193:
                raise ValueError(f"Unexpected height registration in {file}")
            x0, x1 = max(left, int(ds.bounds.left)), min(right, int(ds.bounds.right))
            y0, y1 = max(bottom, int(ds.bounds.bottom)), min(top, int(ds.bounds.top))
            if x0 >= x1 or y0 >= y1:
                continue
            window = from_bounds(x0, y0, x1, y1, ds.transform)
            frame[top - y1 : top - y0, x0 - left : x1 - left] = ds.read(
                1, window=window, masked=True
            ).filled(np.nan)
    return frame


def height_labels(points, mask, base, gsd, dsm, ground):
    """Label only persistent convex/concave profiles or smooth planes inside the roof."""
    delta = (points[:, 1] - points[:, 0]) * gsd
    length = np.linalg.norm(delta, axis=1)
    axis = delta / length[:, None]
    normal = np.stack((-axis[:, 1], axis[:, 0]), axis=1)
    t = np.linspace(0.12, 0.88, 9)
    stations = points[:, :1] + t[None, :, None] * (points[:, 1:] - points[:, :1])
    # The height raster is independent of optical detection and has one-metre cells.
    # Fit flank slopes outside the rounded crest of the rasterized fold.
    offsets = np.array([-2.25, -1.0, 0.0, 1.0, 2.25])
    samples = stations[:, :, None] + offsets[None, None, :, None] * normal[:, None, None] / gsd
    ij = np.clip(np.rint(samples).astype(int), 0, SIZE - 1)
    inside = mask[ij[..., 1], ij[..., 0]].all(axis=2)
    # Convert aerial pixel centres to local LiDAR centre indexes (both grids north-up).
    coords = (samples + 0.5) * gsd + base
    mapping = np.stack([coords[..., 1], coords[..., 0]])
    z = map_coordinates(dsm, mapping, order=1, mode="constant", cval=np.nan, prefilter=False)
    g = map_coordinates(ground, mapping, order=1, mode="constant", cval=np.nan, prefilter=False)
    good = inside & np.all(np.isfinite(z) & np.isfinite(g) & (z - g > 1.8) & (z - g < 35), axis=2)
    left, right = (z[:, :, 2] - z[:, :, j] for j in (0, 4))
    bend = (left + right) / 2.25
    labels = np.full(len(points), -1, dtype=int)
    for i in np.flatnonzero((good.sum(axis=1) >= 4) & (length >= 1.7)):
        ok = good[i]
        curvature, left_grade, right_grade = bend[i, ok], left[i, ok] / 2.25, right[i, ok] / 2.25
        mid = z[i, ok, 2]
        along = t[ok] * length[i]
        grade, intercept = np.polyfit(along, mid, 1)
        if (
            np.max(np.abs(mid - grade * along - intercept)) > 0.46
            or np.percentile(np.abs(curvature - np.median(curvature)), 80) > 0.23
            or max(np.median(np.abs(left_grade)), np.median(np.abs(right_grade))) > 1.05
        ):
            continue
        if (np.abs(curvature) < 0.13).mean() >= 0.75:
            labels[i] = 0
        elif (curvature < -0.20).mean() >= 0.70 and max(
            np.median(left_grade), np.median(right_grade)
        ) < -0.045:
            labels[i] = 3
        elif (curvature > 0.20).mean() >= 0.70 and min(
            np.median(left_grade), np.median(right_grade)
        ) > 0.045:
            if abs(grade) <= 0.11:
                labels[i] = 1
            elif 0.15 <= abs(grade) <= 0.85:
                labels[i] = 2
    return labels


def prepare_window(job, *, valley_context=False):
    from .. import fold_valleys

    wid, split, ids, cache = job
    cv2.setNumThreads(1)
    target = cache / (wid + ".npz")
    if target.exists():
        return wid, split
    meta = json.loads((IMAGERY / "windows" / (wid + ".json")).read_bytes())
    file = IMAGERY / "windows" / (wid + ".png")
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Aerial checksum changed for {wid}")
    x, rx, ax, y, ay, ry = meta["transform"]
    if ax or ay or abs(rx + ry) > 1e-8 or meta["shape"][0] != meta["shape"][1]:
        raise ValueError("A square north-up source is required")
    with Image.open(file) as source:
        photo = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    gsd = rx * meta["shape"][1] / SIZE
    bounds = (
        int(np.floor(x)) - 3,
        int(np.floor(y - SIZE * gsd)) - 3,
        int(np.ceil(x + SIZE * gsd)) + 3,
        int(np.ceil(y)) + 3,
    )
    dsm = height_grid(ELEVATION / "dsm", bounds)
    dem = height_grid(ELEVATION / "dem", bounds)
    base = np.array([x - bounds[0] - 0.5, bounds[3] - y - 0.5])
    features, labels, buildings, native = [], [], [], []
    outline = json.loads((IMAGERY / "outlines" / (wid + ".geojson")).read_bytes())
    for feat in outline["features"]:
        ident = feat["properties"]["building_id"]
        if ident not in ids:
            continue
        poly = affine_transform(
            shape(feat["geometry"]), [1 / gsd, 0, 0, -1 / gsd, -x / gsd - 0.5, y / gsd - 0.5]
        )
        points, rows = model.extract(photo, poly, gsd)
        if valley_context:
            points, rows, original_count = fold_valleys.candidates(
                photo, poly, gsd, native=(points, rows)
            )
            rows = fold_valleys.features(photo, poly, gsd, points, rows)
        if not len(rows):
            continue
        mask = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(poly.exterior.coords)).astype(np.int32)], 1)
        for hole in poly.interiors:
            cv2.fillPoly(mask, [np.rint(np.asarray(hole.coords)).astype(np.int32)], 0)
        target_labels = height_labels(points, mask, base, gsd, dsm, dem)
        eligible = target_labels >= 0
        if valley_context:
            native.extend((np.arange(len(rows)) < original_count)[eligible])
        features.extend(rows[eligible])
        labels.extend(target_labels[eligible])
        buildings.extend([ident] * eligible.sum())
    save_arrays(
        target,
        x=np.asarray(features, np.float32).reshape(
            -1, len(fold_valleys.FEATURES if valley_context else model.FEATURES)
        ),
        y=np.array(labels, dtype=np.int64),
        building=np.array(buildings, dtype=np.int64),
        **({"native": np.asarray(native, bool)} if valley_context else {}),
    )
    return wid, split


def jobs_for(cache, per_window):
    hires_teacher.set_source("linz-chc-2025-0075", Path("."))
    crops, _ = hires_teacher.load_records(Path("."))
    windows = {w["id"]: w for w in crops["windows"]}
    splits = assign_splits(sorted(windows), key=lambda w: windows[w].get("shared_id") or w)
    outline_manifest = json.loads((IMAGERY / "outlines/manifest.json").read_bytes())["windows"]
    frames = []
    seen, jobs = set(), []
    for wid in sorted(windows):
        outline_bytes = (IMAGERY / "outlines" / (wid + ".geojson")).read_bytes()
        if hashlib.sha256(outline_bytes).hexdigest() != outline_manifest[wid]["sha256"]:
            raise ValueError(f"Outline checksum changed for {wid}")
        outline = json.loads(outline_bytes)
        meta = json.loads((IMAGERY / "windows" / (wid + ".json")).read_bytes())
        x, res, _, y, _, _ = meta["transform"]
        width = meta["shape"][1] * res
        footprint = box(x, y - width, x + width, y)
        if any(
            splits[wid] != split and footprint.intersection(other).area > 0.01
            for split, other in frames
        ):
            raise ValueError("Aerial pixels overlap between geographic splits")
        frames.append((splits[wid], footprint))
        inner = footprint.buffer(-2, join_style="mitre")
        ids = []
        for feat in outline["features"]:
            geom = shape(feat["geometry"])
            ident = feat["properties"]["building_id"]
            if (
                ident not in seen
                and geom.geom_type == "Polygon"
                and geom.is_valid
                and 35 <= geom.area <= 1600
                and inner.covers(geom)
            ):
                ids.append(ident)
        chosen = sorted(set(ids), key=lambda i: hashlib.sha256(f"{SEED}:{i}".encode()).digest())[
            :per_window
        ]
        seen.update(chosen)
        jobs.append((wid, splits[wid], set(chosen), cache))
    return jobs


def fit(jobs, out, source_identity):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    ds, counts = {}, {}
    for split in SPLITS:
        X, Y, buildings = [], [], set()
        windows = [j for j in jobs if j[1] == split]
        for wid, _, _, cache in windows:
            with np.load(cache / (wid + ".npz")) as arr:
                X.append(arr["x"])
                Y.append(arr["y"])
                buildings.update(arr["building"])
        X, Y = np.concatenate(X), np.concatenate(Y)
        ds[split] = (X, Y)
        counts[split] = {
            "windows": [w[0] for w in windows],
            "buildings": len(buildings),
            "heightLabels": dict(
                zip(model.KINDS, np.bincount(Y, minlength=4).tolist(), strict=True)
            ),
        }
    X, Y = ds["train"]
    mean, scale = X.mean(axis=0), np.maximum(X.std(axis=0), 0.0001)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 56), nn.ReLU(), nn.Linear(56, 32), nn.ReLU(), nn.Linear(32, 4)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002)
    # Preserve the observed prior so the resulting precision can be measured directly.
    train_x, train_y = torch.from_numpy((X - mean) / scale), torch.from_numpy(Y)
    vx, vy = ds["val"]
    valid = torch.from_numpy((vx - mean) / scale)
    best, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(65):
        for batch in torch.randperm(len(Y)).split(384):
            loss = nn.functional.cross_entropy(net(train_x[batch]), train_y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = nn.functional.cross_entropy(net(valid), torch.from_numpy(vy)).item()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= 9:
            break
    net.load_state_dict(best_state)
    params = {
        "mean": mean,
        "scale": scale,
        "classes": np.array(model.KINDS),
        "features": np.array(model.FEATURES),
    }
    for i, layer in enumerate((net[0], net[2], net[4])):
        params[f"w{i}"] = layer.weight.detach().numpy().T
        params[f"b{i}"] = layer.bias.detach().numpy()
    probs = model.probabilities(vx, params)
    winners = probs.argmax(axis=1)
    thresholds = [1.0]
    for cls in range(1, 4):
        # Select on validation only. Suppress a type if the target precision lacks support.
        threshold = 1.01
        for cut in np.arange(0.40, 0.96, 0.025):
            include = (winners == cls) & (probs[:, cls] >= cut)
            if include.sum() >= 15 and (vy[include] == cls).mean() >= 0.74:
                threshold = float(np.round(cut, 3))
                break
        thresholds.append(threshold)
    params["thresholds"] = np.asarray(thresholds)
    report = {
        "version": model.BASE_VERSION,
        "seed": SEED,
        "selectionEpoch": best_epoch + 1,
        "sourceDigest": source_identity,
        "trainingScaleMPerPixel": 0.2359375,
        "imagery": "Christchurch 0.075m Urban Aerial Photos (2025)",
        "outlines": "NZ Building Outlines",
        "heights": "Canterbury Christchurch LiDAR 1m DSM and DEM (2024–2025)",
        "attribution": "Toitū Te Whenua Land Information New Zealand, CC BY 4.0",
        "reference": "Height-derived labels on visible candidate segments with measurable roof on both sides",
        "candidateClassOrder": list(model.KINDS),
        "thresholds": dict(zip(model.KINDS, thresholds, strict=True)),
        "splits": counts,
    }
    for split in ("val", "test"):
        x, y = ds[split]
        p = model.probabilities(x, params)
        cls = p.argmax(axis=1)
        pred = np.where(p.max(axis=1) >= params["thresholds"][cls], cls, 0)
        cm = np.zeros((4, 4), dtype=int)
        np.add.at(cm, (y, pred), 1)
        counts[split]["heightConfusionActualRows"] = cm.tolist()
    out.parent.mkdir(parents=True, exist_ok=True)
    report["checkpointSha256"] = save_arrays(out, **params)
    atomic_text(out.with_suffix(".json"), json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({s: {k: v for k, v in d.items() if k != "windows"} for s, d in counts.items()}),
        flush=True,
    )
    print("Thresholds", thresholds, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--per-window", type=int, default=55)
    p.add_argument("--cache", type=Path, default=Path(".run/fold-student"))
    p.add_argument("--output", type=Path, default=model.WEIGHTS)
    args = p.parse_args()
    # Changing inputs or feature/teacher code must invalidate the preparation cache.
    identity = hashlib.sha256(Path(__file__).read_bytes() + Path(model.__file__).read_bytes())
    for file in (
        IMAGERY / "provenance.json",
        IMAGERY / "outlines/manifest.json",
        ELEVATION / "catalog.json",
    ):
        identity.update(file.read_bytes())
    source = hashlib.sha256()
    for meta in sorted((IMAGERY / "windows").glob("*.json")):
        source.update(meta.read_bytes())
    for file in (IMAGERY / "outlines/manifest.json", ELEVATION / "catalog.json"):
        source.update(file.read_bytes())
    elevation_catalog = json.loads((ELEVATION / "catalog.json").read_bytes())
    for layer in ("dsm", "dem"):
        for name, meta in elevation_catalog["layers"][layer]["tiles"].items():
            with (ELEVATION / layer / (name + ".tiff")).open("rb") as tile:
                if hashlib.file_digest(tile, "sha256").hexdigest() != meta["expected_sha256"]:
                    raise ValueError(f"Unverified {layer} tile {name}")
    identity.update(source.digest())
    cache = args.cache / f"{identity.hexdigest()[:16]}-{args.per_window}"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(cache, args.per_window)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(prepare_window, jobs), start=1):
            if i % 10 == 0:
                print(f"Prepared {i}/{len(jobs)} aerial windows", flush=True)
    fit(jobs, args.output, source.hexdigest())


if __name__ == "__main__":
    main()

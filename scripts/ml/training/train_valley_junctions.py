"""Train a roof-junction review ranker with surveyed positives and every measured competing seam."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from shapely import union_all
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon

from .. import valley_branches, valley_junctions
from ..scene_training import atomic_json
from . import swiss_valley_labels as survey
from .heldout_valley_roofs import surveyed_valleys
from .train_fold_retrace import save_arrays
from .train_valley_branches import PRIMARY, export, matching
from .train_valleys import register_eaves

WORK = Path(".run/valley-priority-v4")
MODEL = valley_branches.WEIGHTS.with_name("valley-junctions-v4.npz")
CONFIRM = survey.MANIFEST.with_name("bern-2021-priority-confirmation.json")


def training_tiles():
    return json.loads(survey.MANIFEST.read_bytes())["tiles"]


def registered_roofs(folder, key, spec, *, fine=False):
    survey.verify(folder / (key + ".tif"), spec)
    sizes = [4238, 8000] if fine else [4238]
    images = []
    with rasterio.open(folder / (key + ".tif")) as ds:
        for size in sizes:
            pixels = ds.read((1, 2, 3), out_shape=(3, size, size), resampling=Resampling.average)
            images.append(Image.fromarray(np.moveaxis(pixels, 0, 2)))
    for index, (ident, triangles) in enumerate(
        json.loads((folder / (key + ".roofs.json")).read_bytes())
    ):
        tri = np.asarray(triangles)
        outline = union_all([Polygon(t[:, :2]) for t in tri])
        if outline.geom_type != "Polygon" or not outline.is_valid or not 35 <= outline.area <= 1600:
            continue
        # Both resolutions occur in development. Every physical building belongs to exactly one tile.
        k = index % len(sizes)
        size, photo = sizes[k], images[k]
        gsd = 1000 / size
        poly = affine_transform(outline, [1 / gsd, 0, 0, -1 / gsd, -0.5, size - 0.5])
        shift = register_eaves(photo, poly, gsd)
        poly = translate(poly, xoff=shift[0], yoff=shift[1])
        yield ident, photo, poly, gsd, shift, tri


def world_points(points, shift, gsd):
    world = (np.asarray(points).reshape(-1, 2, 2) - shift + 0.5) * gsd
    world[:, :, 1] = 1000 - world[:, :, 1]
    return world


def prepare(key):
    cv2.setNumThreads(1)
    features, labels, lines, truths, ranges = [], [], [], [], []
    ix = nr = 0
    for _, photo, roof, gsd, shift, tri in registered_roofs(
        PRIMARY, key, training_tiles()[key], fine=True
    ):
        pts, x, _ = valley_junctions.measurements(photo, roof, gsd)
        world = world_points(pts, shift, gsd)
        refs = np.asarray(surveyed_valleys(tri)).reshape(-1, 2, 2)
        if len(pts):
            features.append(x)
        lines.extend(world)
        truths.extend(refs)
        labels.extend(matching(refs, world).any(axis=0))
        ranges.append([ix, ix + len(world), nr, nr + len(refs)])
        ix += len(world)
        nr += len(refs)
    save_arrays(
        WORK / ("junctions-" + key + ".npz"),
        x=np.concatenate(features),
        y=np.array(labels),
        ranges=np.array(ranges),
        points=np.array(lines),
        refs=np.array(truths),
    )
    print(key, "roofs", len(ranges), "samples", ix, "matches", sum(labels), flush=True)


def fit(destination):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    from . import train_fold_retrace as nz

    splits = training_tiles()
    train = [k for k, v in splits.items() if v["split"] == "train"]
    val = [k for k, v in splits.items() if v["split"] == "val"]
    nz_jobs = nz.jobs_for(WORK, 55)
    nz_train = [k for k, group, _, _ in nz_jobs if group == "train"]
    nz_val = [k for k, group, _, _ in nz_jobs if group == "val"]
    x, y, weights = [], [], []
    sources = {}
    for name, keys in (("Bern", train), ("Christchurch", nz_train)):
        local_x, local_y = [], []
        roof_count = reference_count = 0
        for tile in keys:
            with np.load(WORK / ("junctions-" + tile + ".npz")) as data:
                labels = data["y"]
                usable = data["usable"] if "usable" in data else np.ones(len(labels), bool)
                local_x.append(data["x"][usable])
                local_y.append(labels[usable])
                roof_count += len(data["ranges"])
                reference_count += len(data["refs"])
        X, Y = np.concatenate(local_x), np.concatenate(local_y)
        x.append(X)
        y.append(Y)
        # Balance the geographic sources and the two label types within each source.
        # Unknown LiDAR profiles have already been excluded.
        weights.append(np.where(Y, 0.3 / max(1, Y.sum()), 0.7 / max(1, (~Y).sum())))
        sources[name] = dict(
            roofs=roof_count, valleys=reference_count, positives=int(Y.sum()), samples=len(Y)
        )
    x, y, weights = np.concatenate(x), np.concatenate(y), np.concatenate(weights)
    weights *= len(weights) / weights.sum()
    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        max_depth=6,
        min_samples_leaf=30,
        learning_rate=0.075,
        l2_regularization=3,
        early_stopping=False,
        random_state=173,
    )
    with threadpool_limits(limits=4):
        model.fit(x, y, sample_weight=weights)
        params = export(model)
        check = x[::103]
        if not np.allclose(
            valley_branches.probabilities(check, params), model.predict_proba(check)[:, 1]
        ):
            raise ValueError("Export differs from trained ranking")
    # Calibrate displacement at the requested two-check budget. Each threshold competes
    # with the original survey scores on the same measurements, separately in both tiles.
    from ..experiments.roof_benchmark.reviews import line_match_pairs

    cuts = (0.35, 0.50, 0.65, 0.75, 0.85, 0.925, 1.01)
    protect = (0.50, 0.75, 0.90, 1.01)
    cohorts = [*val, "Christchurch"]
    policies = [(t, h) for t in cuts[:-1] for h in protect] + [(1.01, 1.01)]
    checks = {
        key: {name: dict(drawn=0, matched=0, confirmedWrong=0) for name in cohorts}
        for key in policies
    }
    roof_total = 0
    for tile in [*val, *nz_val]:
        name = "Christchurch" if tile in nz_val else tile
        with np.load(WORK / ("junctions-" + tile + ".npz")) as data:
            pts, refs, X, labels = data["points"], data["refs"], data["x"], data["y"]
            wrong = data["usable"] & ~labels if "usable" in data else None
            score = valley_branches.probabilities(X, params)
            roof_total += len(data["ranges"])
            for a, b, c, d in data["ranges"]:
                physical = pts[a:b]
                learned, original = score[a:b], X[a:b, 8]
                # Identical pairs arise under multiple policies; score each unique pair once.
                judged = {}
                limit = len(valley_branches.select(physical, original, 1, limit=2, minimum=0.001))
                for cut, hold in policies:
                    priority = np.where(
                        original >= hold,
                        2 + original,
                        np.where(learned >= cut, 1 + learned, original),
                    )
                    ids = tuple(
                        valley_branches.select(physical, priority, 1, limit=limit, minimum=0.001)
                    )
                    if ids not in judged:
                        hits = line_match_pairs(refs[c:d].tolist(), physical[list(ids)].tolist())
                        missed_indices = [
                            a + ids[i] for i in range(len(ids)) if i not in {j for _, j in hits}
                        ]
                        wrong_count = (
                            len(missed_indices)
                            if wrong is None
                            else int(wrong[missed_indices].sum())
                        )
                        judged[ids] = len(ids), len(hits), wrong_count
                    stat = checks[cut, hold][name]
                    for key, num in zip(
                        ("drawn", "matched", "confirmedWrong"), judged[ids], strict=True
                    ):
                        stat[key] += num
    baseline = checks[1.01, 1.01]
    stable = [
        policy
        for policy, stat in checks.items()
        if all(
            stat[k]["matched"] >= baseline[k]["matched"]
            and stat[k]["confirmedWrong"] <= baseline[k]["confirmedWrong"]
            for k in cohorts
        )
    ]
    threshold, hold = max(
        stable,
        key=lambda t: (
            sum(v["matched"] for v in checks[t].values()),
            -sum(v["confirmedWrong"] for v in checks[t].values()),
            t[0],
            -t[1],
        ),
    )
    validation = [dict(minimum=t, protect=h, byRegion=stat) for (t, h), stat in checks.items()]
    sha = save_arrays(destination, **params, minimum=np.array(threshold), protect=np.array(hold))
    atomic_json(
        destination.with_suffix(".json"),
        dict(
            checkpointSha256=sha,
            training=sources,
            trainingTiles=train,
            validationTiles=val,
            trainingWindows=nz_train,
            validationWindows=nz_val,
            validationRoofs=roof_total,
            calibration=validation,
            reviewMinimum=threshold,
            retainSurveyScore=hold,
            sourceManifestSha256=hashlib.sha256(survey.MANIFEST.read_bytes()).hexdigest(),
            lidarManifestSha256=hashlib.sha256(
                (nz.IMAGERY / "outlines/manifest.json").read_bytes()
            ).hexdigest(),
        ),
    )
    print(
        "ranker",
        sha,
        "calibrated review cut",
        threshold,
        hold,
        checks[threshold, hold],
        baseline,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("--weights-out", type=Path, default=MODEL)
    args = parser.parse_args()
    if args.stage == "prepare":
        WORK.mkdir(exist_ok=True, parents=True)
        survey.ensure_partitions(PRIMARY)
        with ProcessPoolExecutor(max_workers=7) as pool:
            list(
                pool.map(
                    prepare,
                    [k for k, v in training_tiles().items() if v["split"] in ("train", "val")],
                )
            )
    else:
        fit(args.weights_out)

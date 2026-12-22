"""Train and validate complete valley-branch selection on separate geographic tiles of surveyed roofs."""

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
from shapely import distance, union_all
from shapely import points as to_points
from shapely.affinity import affine_transform, translate
from shapely.geometry import LineString, Polygon

from .. import fold_retrace
from .. import valley_branches as branch
from ..scene_training import atomic_json
from . import swiss_valley_labels as survey
from .heldout_valley_roofs import surveyed_valleys
from .train_fold_retrace import save_arrays
from .train_valleys import register_eaves

CACHE = Path(".run/valley-branches")
PRIMARY = Path(".run/valleys-v2")
NEW_TILES = survey.MANIFEST.with_name("bern-2021-branch-confirmation.json")


def matching(refs, points):
    """List all valid pairs. Train endpoint selection with the same two-sided metric used by the judge."""
    if not len(refs) or not len(points):
        return np.zeros((len(refs), len(points)), bool)
    refs, points = np.asarray(refs), np.asarray(points)
    lr, ur, _ = fold_retrace._directions(refs)
    lp, up, _ = fold_retrace._directions(points)
    is_short = lr[:, None] <= lp
    d = points[None, :, 0] - refs[:, None, 0]
    along = np.einsum("ijk,ik->ij", d, ur)
    across = d[:, :, 0] * ur[:, None, 1] - d[:, :, 1] * ur[:, None, 0]
    cosine = ur @ up.T
    ok = (abs(cosine) >= np.cos(np.radians(10))) & (
        np.minimum(lr[:, None], lp) >= 0.5 * np.maximum(lr[:, None], lp) - 1e-8
    )
    ok &= (np.minimum(along, along + cosine * lp) <= lr[:, None] + 0.5) & (
        np.maximum(along, along + cosine * lp) >= -0.5
    )
    ok &= abs(across) < 0.5 + np.sqrt(np.maximum(0, 1 - cosine**2)) * lp
    mask = np.zeros_like(ok)
    for i, j in zip(*np.where(ok), strict=True):
        a, b = LineString(refs[i]), LineString(points[j])
        shorter, longer = (refs[i], b) if is_short[i, j] else (points[j], a)
        # Distance to a segment is convex along the shorter segment, so both ends suffice.

        if distance(to_points(shorter), longer).max() > 0.5:
            continue
        mask[i, j] = (
            min(
                a.intersection(b.buffer(0.5, cap_style="flat")).length / lr[i],
                b.intersection(a.buffer(0.5, cap_style="flat")).length / lp[j],
            )
            >= 0.5
        )
    return mask


def tile_data(job):
    tile, spec, folder, out = job
    cv2.setNumThreads(1)
    survey.verify(folder / (tile + ".tif"), spec)
    size = 4238
    gsd = 1000 / size
    with rasterio.open(folder / (tile + ".tif")) as ds:
        origin = np.array(list(map(int, tile.split("-")))) * 1000
        if (
            ds.crs.to_epsg() != 2056
            or ds.res != (0.1, 0.1)
            or not np.allclose(tuple(ds.bounds), (*origin, *(origin + 1000)), rtol=0, atol=0.01)
        ):
            raise ValueError("Unregistered survey photograph")
        photo = Image.fromarray(
            np.moveaxis(
                ds.read((1, 2, 3), out_shape=(3, size, size), resampling=Resampling.average), 0, 2
            )
        )
    identifiers, ranges, shifts = [], [], []
    features, points, targets, ys = [], [], [], []
    ix = nr = 0
    for ident, triangles in json.loads((folder / (tile + ".roofs.json")).read_bytes()):
        tri = np.asarray(triangles)
        outline = union_all([Polygon(t[:, :2]) for t in tri])
        if outline.geom_type != "Polygon" or not outline.is_valid or not 35 <= outline.area <= 1600:
            continue
        poly = affine_transform(outline, [1 / gsd, 0, 0, -1 / gsd, -0.5, size - 0.5])
        shift = register_eaves(photo, poly, gsd)
        poly = translate(poly, xoff=shift[0], yoff=shift[1])
        pts, x, _ = branch.generate(photo, poly, gsd)
        world = (pts - shift + 0.5) * gsd
        world[:, :, 1] = 1000 - world[:, :, 1]
        refs = np.asarray(surveyed_valleys(tri)).reshape(-1, 2, 2)
        hits = matching(refs, world).any(axis=0)
        if len(pts):
            features.append(x)
        points.extend(world)
        targets.extend(refs)
        ys.extend(hits)
        identifiers.append(ident)
        ranges.append((ix, ix + len(pts), nr, nr + len(refs)))
        shifts.append(shift)
        ix += len(pts)
        nr += len(refs)
    sha = save_arrays(
        out / (tile + ".npz"),
        x=np.concatenate(features),
        y=np.asarray(ys),
        points=np.asarray(points),
        refs=np.asarray(targets).reshape(-1, 2, 2),
        ranges=np.asarray(ranges),
        ids=np.array(identifiers),
        shifts=np.array(shifts),
    )
    print(
        tile,
        "roofs",
        len(ranges),
        "branches",
        len(ys),
        "surveyed",
        len(targets),
        "positive proposals",
        int(sum(ys)),
        sha[:12],
        flush=True,
    )


def fingerprint():
    import ast
    import inspect

    dependencies = (
        branch.generate,
        branch._features,
        branch._alignment,
        branch._outline,
        branch._optical,
        branch._skeleton,
        branch._junctions,
        branch._unique,
        branch._hypotheses,
        branch._linked,
        matching,
        tile_data,
        register_eaves,
        surveyed_valleys,
        survey.roof_heights,
        fold_retrace._corners,
        fold_retrace._directions,
    )
    definitions = "".join(ast.dump(ast.parse(inspect.getsource(fn))) for fn in dependencies)
    return hashlib.sha256(
        definitions.encode()
        + branch.OFFSETS.tobytes()
        + branch.STATIONS.tobytes()
        + survey.MANIFEST.read_bytes()
        + NEW_TILES.read_bytes()
    ).hexdigest()


def folders():
    return [
        (PRIMARY, json.loads(survey.MANIFEST.read_bytes())),
        (CACHE, json.loads(NEW_TILES.read_bytes())),
    ]


def prepare(workers):
    out = CACHE / ("features-" + fingerprint()[:16])
    out.mkdir(exist_ok=True, parents=True)
    jobs = []
    folder, manifest = folders()[0]
    survey.ensure_partitions(folder)
    for tile, spec in manifest["tiles"].items():
        if spec["split"] in ("train", "val") and not (out / (tile + ".npz")).is_file():
            jobs.append((tile, spec, folder, out))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(tile_data, jobs))


def export(model):
    trees = [v[0].nodes for v in model._predictors]
    sizes = np.asarray([len(a) for a in trees])
    start = np.r_[0, np.cumsum(sizes[:-1])]
    nodes = np.concatenate(trees)
    offsets = np.repeat(start, sizes)
    return dict(
        start=start.astype(np.int32),
        leaf=nodes["is_leaf"].astype(bool),
        feature=nodes["feature_idx"].astype(np.int16),
        cut=nodes["num_threshold"],
        value=nodes["value"],
        left=(nodes["left"] + offsets).astype(np.int32),
        right=(nodes["right"] + offsets).astype(np.int32),
        bias=model._baseline_prediction.ravel()[0],
        depth=nodes["depth"].max(),
    )


def fit(destination):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    cache = CACHE / ("features-" + fingerprint()[:16])
    manifest = folders()[0][1]
    split = {
        s: [k for k, v in manifest["tiles"].items() if v["split"] == s] for s in ("train", "val")
    }
    train_roofs = train_references = 0
    x, y = [], []
    for k in split["train"]:
        with np.load(cache / (k + ".npz")) as rows:
            train_roofs += len(rows["ids"])
            train_references += len(rows["refs"])
            x.append(rows["x"])
            y.append(rows["y"])
    x, y = np.concatenate(x), np.concatenate(y)
    # Weight rare correct branches and subsample the abundant negatives deterministically.
    rng = np.random.default_rng(8021)
    sample = y | (rng.random(len(y)) < 0.56)
    model = HistGradientBoostingClassifier(
        max_iter=145,
        max_leaf_nodes=23,
        max_depth=8,
        min_samples_leaf=35,
        learning_rate=0.075,
        l2_regularization=2,
        early_stopping=False,
        random_state=8021,
    )
    with threadpool_limits(limits=5):
        model.fit(x[sample], y[sample], sample_weight=np.where(y[sample], 3.0, 1.0))
        params = export(model)
        check = x[:: max(1, len(x) // 400)]
        if not np.allclose(
            branch.probabilities(check, params), model.predict_proba(check)[:, 1], atol=1e-8
        ):
            raise ValueError("Export differs from the fitted classifier")
    # Resolve duplicates per roof before calibration; validation precision counts every unmatched line as an error.
    validations = []
    from ..experiments.roof_benchmark.reviews import line_match_pairs

    for tile in split["val"]:
        with np.load(cache / (tile + ".npz")) as r:
            scores = branch.probabilities(r["x"], params)
            pts, refs = r["points"], r["refs"]
            for a, b, c, d in r["ranges"]:
                ids = branch.select(pts[a:b], scores[a:b], 1, limit=6, minimum=0.055)
                validations.append((scores[a:b][ids], pts[a:b][ids], refs[c:d]))
    thresholds = np.r_[np.arange(0.08, 0.9, 0.025), 0.92, 0.945, 0.97, 0.985, 0.995]
    validation = []
    for t in thresholds:
        n = hit = 0
        for score, pts, refs in validations:
            kept = pts[score >= t]
            n += len(kept)
            hit += len(line_match_pairs(refs.tolist(), kept.tolist()))
        validation.append(
            dict(cut=round(float(t), 5), drawn=n, matched=hit, precision=hit / n if n else 0)
        )
    # An automatic addition must have at least ten validation matches at >=80% exact precision.
    automatic = next(
        (r["cut"] for r in validation if r["matched"] >= 10 and r["precision"] >= 0.80), 1.01
    )
    # More permissive suggestions must still achieve >=35% exact precision across whole validation roofs.
    review = next(
        (r["cut"] for r in validation if r["matched"] >= 10 and r["precision"] >= 0.35), 1.01
    )
    params["thresholds"] = np.array([automatic, review])
    sha = save_arrays(destination, **params)
    atomic_json(
        destination.with_suffix(".json"),
        dict(
            version=branch.VERSION,
            checkpointSha256=sha,
            thresholds=params["thresholds"].tolist(),
            trainingTiles=split["train"],
            validationTiles=split["val"],
            trainRoofs=train_roofs,
            trainReferenceValleys=train_references,
            trainCandidateCount=len(y),
            trainPositiveCandidates=int(y.sum()),
            trainingSourceSha256=hashlib.sha256(survey.MANIFEST.read_bytes()).hexdigest(),
            validationRoofs=len(validations),
            validation=validation,
        ),
    )
    print("Frozen", sha, automatic, review, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fit"])
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--weights", type=Path, default=branch.WEIGHTS)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.weights)
    else:
        prepare(args.workers)

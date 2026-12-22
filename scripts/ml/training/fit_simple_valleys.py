"""Fit local trough and whole-branch verifiers using separate buildings for fitting and calibration."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely import affinity, union_all
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_gable_profiles as geometry
from ..scene_training import atomic_json
from . import bend_valley_development as dev
from . import simple_valley_roster as roster
from .fit_valley_edge_routes import agreement
from .train_fold_retrace import save_arrays
from .train_valley_branches import export

WORK, OUT = roster.WORK, roster.OUT
digest = dev.model.DIGEST


def labels(points, along, refs, g):
    if not len(refs):
        return np.zeros(len(points), bool)
    delta = refs[:, 1] - refs[:, 0]
    lengths = np.linalg.norm(delta, axis=1).clip(1e-8)
    axis = delta / lengths[:, None]
    projected = (points[:, None] - refs[:, 0]) * g
    station = np.einsum("ijk,jk->ij", projected, axis)
    gap = abs(np.einsum("ijk,jk->ij", projected, axis[:, ::-1] * [-1, 1]))
    return (
        (abs(along @ axis.T) >= np.cos(np.deg2rad(10)))
        & (gap <= 0.5)
        & (station >= 0)
        & (station <= lengths * g)
    ).any(1)


def development_view(r, tile):
    g = r["g"]
    origin = np.array(r["origin"])
    photo = dev.WORK / "training-photos" / (r["id"] + ".png")
    if digest(photo) != r["image"]:
        raise ValueError("Training aerial changed")
    polys = [Polygon(f["ring"], f["holes"]) for f in r["current"]["roofFaces"]]
    if not polys:
        return None
    shape = union_all(polys)
    if shape.geom_type != "Polygon":
        shape = max(shape.geoms, key=lambda p: p.area)
    # Development graphs and photographs are crops of the signed registered footprint.
    # Tiny quantisation errors in a vector partition do not change its geographic tie.
    z, cell, _, bounds = tile
    anchor = np.asarray(bounds[r["id"]]) / g - 0.5
    delta = np.asarray(shape.bounds) - anchor
    if np.max(abs(delta[:2] - delta[2:])) * g > 0.025 or np.max(abs(delta)) * g > 3.025:
        raise ValueError("Development footprint differs from its registered photo")
    ref = np.full(2, cell / (2 * g) - 0.5) + (delta[:2] + delta[2:]) / 2 - origin
    roof = affinity.translate(shape, -origin[0], -origin[1])
    with Image.open(photo) as im:
        obs = geometry.RoofProfile(im, roof, g, (z, ref, cell))
    if obs.height is None:
        return None
    return obs, roof, origin


def development_sample(r, tile):
    view = development_view(r, tile)
    if view is None:
        return None
    obs, _, origin = view
    g = r["g"]
    refs = np.asarray(r["ref"]["valley"]).reshape(-1, 2, 2) - origin
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(r["id"].encode()).digest()[:8], "big")
    )
    candidates = []
    older = dev.model.points(r["base"], "valley")
    for q in r["current"]["lines"]:
        if q["kind"] == "valley":
            p = np.asarray(q["points"])
            candidates.append((p - origin, 1 if dev.model.aligned(p, older, g) < 0.68 else 2))
    for q in geometry.adjacent_seams(r["current"], g):
        candidates.append((np.asarray(q["points"]) - origin, 3))
    for p in refs:
        d = p[1] - p[0]
        if np.linalg.norm(d) * g < 0.7:
            continue
        u = d / np.linalg.norm(d)
        n = u[::-1] * [-1, 1]
        candidates += [
            (p, 0),
            (p + rng.normal(0, 0.11, (2, 2)) / g, 0),
            (p + n * rng.choice([-1, 1]) * rng.uniform(0.68, 1.6) / g, 0),
            (p + np.array([-u * rng.uniform(0.6, 3), u * rng.uniform(0.6, 3)]) / g, 0),
        ]
    for kind in ("ridge", "hip"):
        rr = r["ref"][kind]
        for j in rng.choice(len(rr), min(6, len(rr)), replace=False):
            candidates.append((np.asarray(rr[j]) - origin, 0))
    if not candidates:
        return None
    segs = np.array([p for p, _ in candidates])
    positions = [obs.stations(p) for p in segs]
    points, along = (np.concatenate(a) for a in zip(*positions, strict=True))
    _, x, rises = obs.features(points, along)
    y = labels(points, along, refs, g)
    whole = agreement(refs * g, segs * g).max(0, initial=0) >= 0.5
    return (
        x,
        y,
        rises,
        np.array([len(p) for p, _ in positions]),
        whole,
        np.array([s for _, s in candidates]),
        np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) * g,
    )


def feature_job(job):
    a, t, i, ids = job
    path = WORK / f"stations-{a}-{t}-{i}.npz"
    stamp = (
        digest(geometry.__file__)
        + digest(__file__)
        + digest(dev.path(job))
        + digest(OUT / "height-sources.json")
        + digest(OUT / "footprint-registration.json.gz")
    )
    if path.is_file():
        with np.load(path) as f:
            if str(f["signature"]) == stamp:
                return
    tile = roster.tile_surface(t)
    from .prepare_parallel_folds import saved

    rows = saved(dev.path(job))["rows"]
    built = [s for r in rows if (s := development_sample(r, tile)) is not None]
    if built:
        cols = [np.concatenate(a) for a in zip(*built, strict=True)]
        save_arrays(
            path,
            **dict(zip(("x", "y", "rise", "count", "whole", "kind", "length"), cols, strict=True)),
            roofs=len(rows),
            observed=len(built),
            signature=stamp,
        )
    else:
        save_arrays(path, roofs=len(rows), observed=0, signature=stamp)
    print(a, t, i, len(built), flush=True)


def load_samples(jobs):
    sets = []
    for a, t, i, _ in jobs:
        with np.load(WORK / f"stations-{a}-{t}-{i}.npz") as f:
            if int(f["observed"]):
                sets.append(
                    {k: f[k] for k in ("x", "y", "rise", "count", "whole", "kind", "length")}
                )
    return {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}


def train():
    from .. import roof_simple_valleys as model

    groups = dev.split()
    fresh = {r["id"] for b in roster.saved(OUT / "footprints.json.gz").values() for r in b}
    if fresh & {r["id"] for rows in groups.values() for r in rows}:
        raise ValueError("Fresh survey overlaps development")
    data = {
        k: load_samples(
            [j for j in dev.batches() if (j[0] == "calibration") == (k == "validation")]
        )
        for k in ("train", "validation")
    }
    fitted, policy, stats = {}, {}, {}
    for name, columns in (("native", 27), ("measured", data["train"]["x"].shape[1])):
        tr, va = data["train"], data["validation"]

        def head(x, y, w):
            est = HistGradientBoostingRegressor(
                max_leaf_nodes=15,
                max_iter=105,
                min_samples_leaf=40,
                learning_rate=0.075,
                l2_regularization=4,
                random_state=43,
                early_stopping=False,
            )
            with threadpool_limits(1):
                est.fit(x, y, sample_weight=w)
            return est

        # Each candidate contributes a bounded number of votes regardless of its length.
        w = np.repeat(np.minimum(1, 24 / np.maximum(1, tr["count"])), tr["count"])
        site = head(tr["x"][:, :columns], tr["y"], w)

        def line_data(s, site=site, columns=columns, name=name):
            with threadpool_limits(1):
                p = site.predict(s["x"][:, :columns])
            ends = np.cumsum(s["count"])
            return np.stack(
                [
                    model.line_features(
                        p[i:j], s["rise"][i:j] if name == "measured" else None, length
                    )
                    for i, j, length in zip(np.r_[0, ends[:-1]], ends, s["length"], strict=True)
                ]
            )

        line = head(line_data(tr), tr["whole"], np.where(tr["kind"] > 0, 2.5, 1.0))
        with threadpool_limits(1):
            p = line.predict(line_data(va))
        policy[name] = {}
        for tag, mask in (("restored", va["kind"] == 1), ("incumbent", va["kind"] == 2)):
            positive = p[mask & va["whole"]]
            # Calibration keeps every matched current branch, with a margin to the weakest.
            policy[name][tag] = (
                float(max(0.005, min(0.52, positive.min() * 0.82))) if len(positive) else 0.005
            )
        # A newly labelled edge has to have a high positive predictive value on other buildings.
        pool = va["kind"] == 3
        levels = np.arange(0.55, 0.971, 0.015)
        options = [
            s
            for s in levels
            if np.count_nonzero(pool & (p >= s)) >= 4
            and np.mean(va["whole"][pool & (p >= s)]) >= 0.86
        ]
        policy[name]["fresh"] = float(min(options)) if options else 1.01
        with threadpool_limits(1):
            station_score = site.predict(va["x"][:, :columns])
        # Cross-sections of survey-confirmed valleys set a low evidence floor for localization.
        policy[name]["section"] = float(
            np.clip(np.quantile(station_score[va["y"]], 0.12), 0.12, 0.4)
        )
        for tag, est in (("site", site), ("line", line)):
            fitted.update({name + "_" + tag + "_" + k: v for k, v in export(est).items()})
        stats[name] = {
            "currentCalibration": [
                dict(
                    kind=tag,
                    lines=int(mask.sum()),
                    matches=int(sum(va["whole"][mask])),
                    falseWithdrawn=int(((p < policy[name][tag]) & mask & ~va["whole"]).sum()),
                    trueWithdrawn=int(((p < policy[name][tag]) & mask & va["whole"]).sum()),
                )
                for tag, mask in (("restored", va["kind"] == 1), ("incumbent", va["kind"] == 2))
            ],
            "calibrationNewEdges": int(pool.sum()),
        }
    wings = json.loads((OUT / "wing-calibration.json").read_bytes())
    policy["pairedGables"] = {k: wings[k] for k in ("enabled", "rule")}
    seams = json.loads((OUT / "measured-seam-calibration.json").read_bytes())
    policy["measuredCuts"] = {k: seams[k] for k in ("threshold", "limit")}
    save_arrays(model.WEIGHTS, **fitted)
    atomic_json(model.CARD, dict(version=model.VERSION, sha256=model.identity(), policy=policy))
    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=[r["id"] for r in groups["train"]],
            validationIds=[r["id"] for r in groups["calibration"]],
            source=digest(geometry.__file__),
            trainingCode=digest(__file__),
            samples={k: dict(stations=len(s["y"]), lines=len(s["whole"])) for k, s in data.items()},
            policy=policy,
            calibration=stats,
            registeredWings=digest(OUT / "wing-calibration.json"),
            registeredCuts=digest(OUT / "measured-seam-calibration.json"),
        ),
    )
    print(policy, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["features", "fit"])
    p.add_argument("--workers", default=7, type=int)
    args = p.parse_args()
    if args.stage == "features":
        with ProcessPoolExecutor(args.workers, initializer=dev.roster.init) as pool:
            list(pool.map(feature_job, dev.batches()))
    else:
        train()

"""Select operating points on independent geographic tiles using the actual emitted geometry."""

import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import Polygon

from .. import first_valley_junctions as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import first_valley_sources as data
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import digest, read, write

# Positive thresholds and bounds are defined before any test labels are opened.
CUTS = (
    0.025,
    0.045,
    0.065,
    0.085,
    0.10,
    0.12,
    0.18,
    0.24,
    0.30,
    0.36,
    0.42,
    0.48,
    0.54,
    0.60,
    0.66,
    0.72,
    0.78,
    0.84,
    0.90,
    0.96,
    1.01,
)
LIMIT = 4


@cache
def frozen_head():
    heads = []
    for name in ("forest", "bay", "bay-groups", "role", "midspan", "presence"):
        with np.load(data.WORK / (name + ".npz")) as file:
            heads.append(dict(file))
    return heads


def outputs(row):
    uid = row["id"]
    graph = read(data.WORK / "graphs/calibration" / (uid + ".json")).get("graph")
    record = dict(
        id=uid, tile=row["spatialGroup"], groups={}, eligible=False, missingParent=graph is None
    )
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    g = row["metresPerPixel"]
    if not graph or not model.eligible(graph, roof, g):
        return record
    roof = model.active(roof, graph)
    record["eligible"] = True
    with np.load(data.WORK / "bank/calibration" / (uid + ".npz")) as d:
        with np.load(data.WORK / "midspan/calibration" / (uid + ".npz")) as mid:
            p, scores, t = model.ranked({**dict(d), **dict(mid)}, *frozen_head())
        ref = d["truth"].tolist()
    for mode, mask in (
        ("fullWidth", t == 1),
        ("junction", t == 0),
        ("bays", t == 2),
        ("midspan", t == 3),
    ):
        # A prefix of one scored list gives exactly the drawings for each higher threshold.
        d = model.apply(
            graph,
            roof,
            g,
            p[mask],
            scores[mask],
            t[mask],
            dict(
                fullWidth=CUTS[0],
                junction=CUTS[0],
                bays=CUTS[0],
                midspan=CUTS[0],
                limit=LIMIT,
                review=2,
            ),
        )
        seq = d["firstValleyJunction"]["added"]
        pts = []
        prefix = []
        for q in seq:
            pts.append((np.asarray(q["points"]) * g).tolist())
            prefix.append(
                dict(confidence=q["score"], hits=len(line_match_pairs(ref, pts)), drawn=len(pts))
            )
        record["groups"][mode] = prefix
    return record


def counts(rs, kind, cut):
    stats = Counter()
    for r in rs:
        seq = [v for v in r["groups"].get(kind, []) if v["confidence"] >= cut]
        if seq:
            v = seq[-1]
            stats.update(
                dict(hits=v["hits"], false=v["drawn"] - v["hits"], hitRoofs=int(v["hits"] > 0))
            )
    return {k: stats[k] for k in ("hits", "false", "hitRoofs")}


def run():
    rows = data.population("calibration")
    with ProcessPoolExecutor(7, initializer=initialise_runtime) as pool:
        rs = list(pool.map(outputs, rows))
    tiles = sorted({r["tile"] for r in rs})
    results = {}
    policy = dict(review=0.16, limit=LIMIT)
    conservative = {}
    for mode in model.POLICIES:
        curve = []
        for cut in CUTS:
            stat = counts(rs, mode, cut)
            by_tile = {
                tile: counts([r for r in rs if r["tile"] == tile], mode, cut) for tile in tiles
            }
            curve.append(dict(cut=cut, **stat, byTile=by_tile))
        results[mode] = curve
        # Require at least two true roofs and a positive balance of recovered versus false lines.
        # Require a gain on at least two geographically distinct calibration tiles.
        feasible = [
            v
            for v in curve
            if v["hitRoofs"] >= 2
            and v["hits"] > v["false"]
            and sum(t["hits"] > 0 for t in v["byTile"].values()) >= 2
        ]
        picked = max(
            feasible, key=lambda v: (v["hits"] - v["false"], v["hits"], v["cut"]), default=None
        )
        conservative[mode] = picked["cut"] if picked else 1.01
        # The trial allows a small measured false-line budget on the calibration
        # roofs. The stricter operating points remain recorded for comparison.
        false_budget = max(1, round(0.02 * sum(r["eligible"] for r in rs)))
        experimental = [v for v in curve if v["hits"] and v["false"] <= false_budget]
        if experimental:
            picked = max(
                experimental, key=lambda v: (v["hits"] - 0.40 * v["false"], v["hits"], v["cut"])
            )
            if picked["hits"] - 0.40 * picked["false"] <= 0:
                picked = None
        policy[mode] = picked["cut"] if picked else 1.01
        print(
            mode,
            [(v["cut"], v["hits"], v["false"]) for v in curve],
            "selected",
            policy[mode],
            flush=True,
        )
    report = read(data.WORK / "fit.json")
    counts_by_tile = {t: sum(r["tile"] == t for r in rs) for t in tiles}
    report.update(
        version=model.VERSION,
        calibrationRoofs=len(rs),
        policy=policy,
        conservativeThresholds=conservative,
        calibrationTiles=counts_by_tile,
        eligibleCalibrationRoofs=sum(r["eligible"] for r in rs),
        calibrationParentFailures=[r["id"] for r in rs if r["missingParent"]],
        calibration={
            mode: next(v for v in curve if v["cut"] == policy[mode])
            for mode, curve in results.items()
        },
    )
    model.MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data.WORK / "forest.npz", model.MODEL.with_suffix(".npz"))
    shutil.copyfile(data.WORK / "bay.npz", model.MODEL.with_name(model.MODEL.name + "-bays.npz"))
    shutil.copyfile(
        data.WORK / "bay-groups.npz", model.MODEL.with_name(model.MODEL.name + "-groups.npz")
    )
    for name, suffix in (("role", "roles"), ("midspan", "midspan"), ("presence", "presence")):
        shutil.copyfile(
            data.WORK / (name + ".npz"),
            model.MODEL.with_name(model.MODEL.name + "-" + suffix + ".npz"),
        )
    write(model.MODEL.with_suffix(".json"), report)
    data.OUT.mkdir(parents=True, exist_ok=True)
    write(data.OUT / "calibration-curves.json", results)
    print("registered", digest(model.MODEL.with_suffix(".json")), flush=True)


if __name__ == "__main__":
    initialise_runtime()
    run()

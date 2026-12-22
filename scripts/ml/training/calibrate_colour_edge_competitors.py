"""Calibrate false-valley vetoes and two-ended additions on disjoint development regions."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import colour_edge_competitors as edge
from .. import colour_edge_junctions as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import calibrate_colour_edge_junctions as cal
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed
from .train_colour_edge_junctions import WORK
from .train_intersecting_pitches import splits
from .valley_span_metrics import measure


@cache
def competing():
    file = model.MODEL.with_name(model.VERSION + "-competing-fold.npz")
    if digest(file) != read(WORK / "competing.json")["weights"]:
        raise ValueError("Changed competing fold weights")
    with np.load(file) as f:
        return dict(f)


def options():
    return [dict(preservePrevious=True)] + [
        dict(opposes=v, admit=a, refit=m, end=e, ceiling=c, support=s, topology=topology)
        for topology in ("all", "raised", "no inner corner")
        for s in (0.20, 0.40, 0.66, 1.01)
        for v in (0.25, 0.38, 0.47, 0.55, 0.64, 0.76)
        for a, m, e, c in (
            (0.52, 0.72, 0.24, 0.55),
            (0.63, 0.72, 0.27, 0.48),
            (0.74, 0.72, 0.30, 0.44),
            (0.85, 0.72, 0.32, 0.40),
            (1.1, 0.72, 0.30, 0.43),
            (1.1, 0.84, 0.30, 0.43),
            (1.1, 1.1, 0.30, 0.43),
        )
    ]


def case(job):
    item, rec, row = job
    cv2.setNumThreads(1)
    graph, g = rec["graph"], rec["g"]
    before = item["old"]
    roof = Polygon(rec["ring"], rec["holes"])
    _, _, _, _, views = photographed(row)
    p = model.calibrate_proposals(item["plan"], cal.held_region(item["region"]), graph)
    plan = edge.evidence(graph, before, p, roof, g, views, competing())
    common = {tuple(sorted(map(tuple, q["points"]))) for q in model.branches(graph).values()}

    def metrics(d):
        pp = [q["points"] for q in model.branches(d).values()]
        new = {i for i, q in enumerate(pp) if tuple(sorted(map(tuple, q))) not in common}
        lines = (np.array(pp) * g).tolist()
        marks = rec["valley"]
        result = measure(marks, lines)
        hits = {k for _, k in line_match_pairs(marks, lines)}
        return np.array(
            [
                len(hits),
                len(pp) - len(hits),
                result["coveredM"],
                len(new - hits),
                len(new & hits),
                len(result["precise"]),
                len(result["whole"]),
                result["unsupportedM"],
            ]
        )

    baseline = metrics(before)
    values = [np.zeros(len(baseline))]
    seen = {}
    for policy in options()[1:]:
        dropped, groups = edge.choose(plan, policy)
        key = (
            dropped,
            tuple(
                tuple(
                    (a["role"], a["role"] >= policy["admit"], a["role"] >= policy["refit"])
                    for a in fits
                )
                for fits in groups
            ),
        )
        if key not in seen:
            seen[key] = metrics(edge.draw(graph, before, roof, g, plan, policy, None)) - baseline
        values.append(seen[key])
    return dict(
        id=item["id"],
        capture=item["capture"],
        region=item["region"],
        positive=bool(rec["valley"]),
        delta=np.array(values).tolist(),
    )


def main():
    meta = {r["id"]: r for r in cal.cal.rows()}
    sources = {r["id"]: r for r in splits()["calibration"]}
    with gzip.open(WORK / "development.jsonl.gz", "rt") as f, ProcessPoolExecutor(7) as pool:
        results = list(
            pool.map(
                case,
                [(r, meta[r["id"]], sources[r["id"]]) for r in map(json.loads, f)],
                chunksize=3,
            )
        )
    report = {}
    for cap in ("single", "multiple"):
        rows = [r for r in results if r["capture"] == cap]
        data = np.array([r["delta"] for r in rows])
        # Reports distinguish the true additional strokes from the false ones, even after a refit.
        all_ = data.sum(0)
        regions = {
            k: data[[r["region"] == k for r in rows]].sum(0) for k in {r["region"] for r in rows}
        }
        safe = [
            i
            for i, d in enumerate(all_)
            if d[1] <= 0 and d[3] <= 0 and all(v[i, 3] <= 1 for v in regions.values())
        ]
        # A false branch can still cover a short stretch of a real valley. Budget at most
        # one matching tolerance per recovered mark or eliminated false addition.
        balanced = [
            i
            for i in safe
            if all_[i, 0] >= 0 and all_[i, 2] >= -max(0.05, 0.5 * (all_[i, 0] - all_[i, 3]))
        ]
        # When all learned policies exceed the development length budget, keep the earlier drawing.
        valid = balanced or [0]

        def value(i, vals=all_):
            hit, fp, length, newfalse, newtrue, ends, full, extra = vals[i]
            return (
                6 * hit
                + 0.65 * length
                - 1.15 * newfalse
                - 0.22 * fp
                + 1.5 * ends
                + full
                - 0.018 * extra
            )

        # When development drawings tie, retain the measured setting with the
        # narrower change to the final drawing. The baseline remains an explicit option.
        best = max(valid, key=value)
        report[cap] = dict(
            roofs=len(rows),
            selected=best,
            policy=options()[best],
            delta=all_[best].round(3).tolist(),
            pooled=all_.round(3).tolist(),
            regions={k: v[best].round(3).tolist() for k, v in regions.items()},
        )
        print(cap, report[cap]["policy"], report[cap]["delta"], flush=True)
    record = dict(
        metrics=[
            "matches",
            "false",
            "coveredM",
            "newFalse",
            "newMatches",
            "bothEnds",
            "whole",
            "unsupportedM",
        ],
        options=options(),
        capture=report,
    )
    write(WORK / "calibration.json", record)
    card = {
        **read(WORK / "fit.json"),
        "roleWeights": digest(WORK / "role-release.npz"),
        "competingWeights": read(WORK / "competing.json")["weights"],
        "placementWeights": read(WORK / "placement.json")["weights"],
        "placementCut": read(WORK / "natural-placement.json")["threshold"],
        "placementMode": read(WORK / "natural-placement.json")["mode"],
        "naturalWeights": read(WORK / "natural-placement.json")["weights"],
        "calibration": digest(WORK / "calibration.json"),
        "developmentRoofs": len(meta),
        "policy": {k: r["policy"] for k, r in report.items()},
    }
    write(model.MODEL.with_suffix(".json"), card)


if __name__ == "__main__":
    main()

"""Rank one possible missing valley per roof for a fixed number of human checks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .query_small_eaves import query
from .roof_skeleton_events import bounded_solver
from .scene_training import atomic_text
from .valley_path_ranking import VERSION


def inspect_roof(row):
    cv2.setNumThreads(1)
    with bounded_solver():
        response = query(
            Path("."),
            row["scene"],
            row["object"],
            row["signature"],
            include_path_pool=True,
        )
    graph = response.get("modelRetrace", {})
    return {
        **row,
        "source": response["sourceSha256"],
        "generated": graph.get("missingPathModel") == VERSION,
        "paths": graph.get("missingPathPool", []),
    }


def shortlist(roofs, budget):
    if budget < 0:
        raise ValueError("The review count must be nonnegative")
    best = []
    for row in roofs:
        if row["paths"]:
            pick = max(row["paths"], key=lambda p: p["score"])
            best.append(
                {
                    **{k: row[k] for k in ("scene", "object", "signature", "source")},
                    "possibleKind": "valley",
                    "points": pick["points"],
                    "score": pick["score"],
                }
            )
    return sorted(best, key=lambda r: (r["score"], r["object"], r["scene"]), reverse=True)[:budget]


def freeze(roster, budget, workers, include_paths):
    roster = [{key: r[key] for key in ("scene", "object", "signature")} for r in roster]
    if len({(r["scene"], r["object"]) for r in roster}) != len(roster):
        raise ValueError("A roof appears more than once in the review batch")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        roofs = list(pool.map(inspect_roof, roster))
    selected = shortlist(roofs, budget)
    return dict(
        model=VERSION,
        roofs=len(roofs),
        budget=budget,
        submitted=len(selected),
        roofsWithOptions=sum(bool(r["paths"]) for r in roofs),
        unavailable=[r["object"] for r in roofs if not r["generated"]],
        selected=selected,
        **({"roofsWithPaths": roofs} if include_paths else {}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roster", type=Path, help="JSON array with scene, object and signature per roof")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--budget", type=int, help="Number of checks. Defaults to five per hundred roofs."
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--include-paths",
        action="store_true",
        help="Include the unfiltered pool for offline evaluation",
    )
    args = p.parse_args()
    roster = json.loads(args.roster.read_bytes())
    budget = round(0.05 * len(roster)) if args.budget is None else args.budget
    if budget < 0 or args.workers < 1:
        p.error("Use a nonnegative budget and at least one worker")
    result = freeze(roster, budget, args.workers, args.include_paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(args.output, json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")

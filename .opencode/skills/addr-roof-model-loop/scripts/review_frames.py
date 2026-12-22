"""Read-only preflight for locked local outlines and paired capture diagnostics."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def border(points, info, epsilon=1.0):
    # Is a long side effectively a straight run along the *old photo* edge?
    # Reverse the affine, including crop and padding, before testing.
    matrix = np.array(info["transform"], float)
    size = np.array(info["size"], float)
    if (
        matrix.shape != (2, 3)
        or not np.isfinite(matrix).all()
        or size.shape != (2,)
        or not np.all(size > 1)
    ):
        raise ValueError("Bad transform")
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("Invalid outline")
    if abs(np.linalg.det(matrix[:, :2])) < 1e-10:
        raise ValueError("Singular transform")
    src = np.linalg.solve(matrix[:, :2], (pts - matrix[:, 2]).T).T
    end = np.roll(src, -1, 0)
    valid = np.linalg.norm(end - src, axis=1) > 2 * epsilon
    # Stored continuous pixel coordinates also permit x=width and y=height.
    # Ignore sub-millipixel roundoff in the inverse affine at that boundary.
    gaps = np.abs(np.column_stack([src, size - 1 - src])).round(3)
    return [
        label
        for side, label in enumerate(("left", "top", "right", "bottom"))
        if np.any(valid & (np.maximum(gaps[:, side], np.roll(gaps[:, side], -1)) <= epsilon))
    ]


def assess(final, registration, tolerance=0.35):
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Bad tolerance")
    if (
        not final
        or len({r["code"] for r in final}) != len(final)
        or {r["code"] for r in final} != set(registration)
    ):
        raise ValueError("Unpaired frame")
    result = []
    for r in final:
        k = r["code"]
        info = registration[k]
        if len(r["sha"]) != 64 or r["sha"] != info["sha"]:
            raise ValueError("Photo changed")
        out = {"code": k, "flags": [], "peers": []}
        result.append(out)
        if "transform" not in info:
            out["flags"].append("missing original")
            continue
        out["border"] = border(r["ring"], info)
        if out["border"]:
            out["flags"].append("possible crop edge")
        g = r["g"]
        if not math.isfinite(g) or g <= 0:
            raise ValueError("Invalid resolution")
        if info["status"] not in ("offset", "close"):
            out["flags"].append("uncertain fit")
        if "px" not in info:
            if "uncertain fit" not in out["flags"]:
                out["flags"].append("uncertain fit")
            continue
        v = np.array(info["px"]) * g
        if v.shape != (2,) or not np.isfinite(v).all():
            raise ValueError("Invalid shift")
        if np.linalg.norm(v) > tolerance:
            out["flags"].append("check offset")
        for peer in final:
            key = peer["code"]
            other = registration[key]
            if (
                key == k
                or not info.get("source")
                or other.get("source") != info["source"]
                or "px" not in other
            ):
                continue
            d = np.asarray(other["px"]) * peer["g"]
            out["peers"].append(
                {"code": key, "disagreementM": round(float(np.linalg.norm(d - v)), 3)}
            )
        if any(p["disagreementM"] > tolerance for p in out["peers"]):
            out["flags"].append("mixed neighbours")
    return {"counts": dict(Counter(f for r in result for f in r["flags"])), "rows": result}


def cross_capture(rows, registration):
    """Only for one verified world pixel grid. Flag overlaps, never merge records."""
    from shapely import Polygon, STRtree

    shapes = []
    for r in rows:
        info = registration[r["code"]]
        origin = np.asarray(info.get("origin"), float)
        if origin.shape != (2,) or not np.isfinite(origin).all() or not info.get("source"):
            raise ValueError("Missing source or native grid origin")
        shape = Polygon(np.asarray(r["ring"]) + origin)
        if shape.is_empty or not shape.is_valid:
            raise ValueError("Invalid outline in common grid")
        shapes.append(shape)
    index = STRtree(shapes)
    hits = []
    for i, p in enumerate(shapes):
        for j in sorted(index.query(p)):
            if j <= i:
                continue
            a, b = rows[i]["code"], rows[j]["code"]
            if registration[a]["source"] == registration[b]["source"]:
                continue
            q = shapes[j]
            area = p.intersection(q).area
            if area > 0:
                hits.append(
                    {"pair": [a, b], "fraction": [round(area / s.area, 4) for s in (p, q)]}
                )
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outlines", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.35)
    parser.add_argument(
        "--common-grid", action="store_true", help="All origins use the same pixel grid"
    )
    args = parser.parse_args()
    rows = json.loads(args.outlines.read_bytes())
    frames = json.loads(args.registration.read_bytes())
    report = assess(rows, frames, args.tolerance)
    if args.common_grid:
        report["crossCapture"] = cross_capture(rows, frames)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

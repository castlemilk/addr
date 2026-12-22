"""Check the finished ridge at its drawn position for a sloping hip or a single roof face."""

import json
from itertools import combinations

import numpy as np

from . import roof_unseeded_ridges as parent

VERSION = "surveyed-roof-topologies-v27.1"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")


def cross_section(t, d, z, at, half):
    window = (abs(t - at) < half) & (abs(d) < 1.34)
    across, height = d[window], z[window]
    offsets = np.arange(-1.05, 1.051, 0.175)
    bins = [height[abs(across - off) < 0.15] for off in offsets]
    zs = np.array([np.median(b) if len(b) >= 2 else np.nan for b in bins])
    good = np.isfinite(zs)
    if good.sum() < 9 or np.count_nonzero(good[4:9]) < 4:
        return None
    # Sample the illustrated axis itself. A crest on a different face can
    # still give a convincing fit to the two flanks of a displaced candidate.
    peaks = []
    for j in range(4, 9):
        if good[[j - 4, j, j + 4]].all():
            peaks.append((min(zs[j] - zs[j - 4], zs[j] - zs[j + 4]), j))
    if not peaks:
        return None
    prominence, apex = max(peaks)
    if prominence >= 0.085:
        return "crest", zs[apex]
    slope, intercept = np.polyfit(offsets[good], zs[good], 1)
    residual = np.quantile(abs(zs[good] - intercept - slope * offsets[good]), 0.88)
    if residual <= 0.058 and prominence < 0.060:
        return "plane", intercept
    return "uncertain", np.nanmedian(zs[5:8])


def check(xyz, p):
    u, length = parent.unit(p)
    xy = xyz[:, :2] - p[0]
    t, d = xy @ u, xy @ parent.normal(u)
    near = (t >= -0.35) & (t <= length + 0.35) & (abs(d) < 1.4)
    t, d, z = t[near], d[near], xyz[near, 2]
    rows = []
    for at in np.linspace(0.12, 0.88, 7) * length:
        observation = cross_section(t, d, z, at, min(0.66, max(0.34, 0.12 * length)))
        if observation:
            rows.append((at, *observation))
    peaks = [r for r in rows if r[1] == "crest"]
    planes = [r for r in rows if r[1] == "plane"]
    grade_readings = [
        (b[2] - a[2]) / (b[0] - a[0])
        for a, b in combinations(rows, 2)
        if b[0] - a[0] > 0.32 * length
    ]
    grade = float(np.median(grade_readings)) if len(grade_readings) >= 3 else None
    # A ridge is approximately level along its bearing. A roof plane must
    # persist on both ends of the proposed line to invalidate a short crease.
    reason = None
    if (
        grade is not None
        and abs(grade) > 0.145
        and sum(np.sign(grade) * np.asarray(grade_readings) > 0.12) >= 0.75 * len(grade_readings)
    ):
        reason = "sloping_crest"
    elif (
        len(planes) >= 3
        and len(planes) > len(peaks)
        and planes[-1][0] - planes[0][0] >= 0.37 * length
    ):
        reason = "single_plane"
    elif len(rows) < 4 or len(peaks) * 2 < len(rows) or peaks[-1][0] - peaks[0][0] < 0.32 * length:
        reason = "crest_unconfirmed"
    return dict(
        reason=reason,
        observed=len(rows),
        crestStations=len(peaks),
        planeStations=len(planes),
        grade=round(grade, 4) if grade is not None else None,
    )


def layer(src, xyz, g, evidence):
    singles = {
        rid
        for edit in src.get("surfaceCrestEdits", [])
        if edit["kind"] == "single_crest"
        for rid in edit["lines"]
    }
    held = {}
    protected = parent.base.parent.weighted.pending(src)
    protected.update(key for join in src.get("gableAbutments", []) for key in join["ridges"])
    protected.update(
        r["id"]
        for r in src["lines"]
        if any(
            (a.get("checked") or a.get("humanEdited"))
            and np.min(np.linalg.norm(np.asarray(r["points"]) - a["point"], axis=1)) * g < 0.25
            for a in src.get("apexes", [])
        )
    )
    wanted = singles - protected
    for r in src["lines"]:
        if (
            r["id"] not in wanted
            or r.get("source") != "measuredSurfaceCrest"
            or r.get("humanEdited")
            or r.get("checked")
        ):
            continue
        if r["id"] not in evidence:
            evidence[r["id"]] = check(xyz, np.asarray(r["points"]) * g)
        result = evidence[r["id"]]
        if result["reason"]:
            held[r["id"]] = {"line": r, "evidence": result}
    return {
        **src,
        "lines": [r for r in src["lines"] if r["id"] not in held],
        "surfaceCrestEdits": [
            e
            for e in src.get("surfaceCrestEdits", [])
            if not any(rid in held for rid in e["lines"])
        ],
        "withheldSurfaceCrests": list(held.values()),
    }


def apply(graph, xyz, g):
    digest = parent.base.parent.weighted.file_hash
    if graph.get("version") != parent.VERSION or graph.get("checkpointSha256") != digest(
        parent.REGISTRATION
    ):
        raise ValueError("Finish the v27 surface crest drawing before checking its sections")
    if json.loads(REGISTRATION.read_bytes()) != {
        "code": digest(__file__),
        "parent": digest(parent.REGISTRATION),
        "version": VERSION,
    }:
        raise ValueError("The registered crest section check changed")
    evidence = {}
    if xyz is not None and len(xyz) >= 50:
        a = layer(graph, xyz, g, evidence)
        b = layer(graph["reviewCrests"], xyz, g, evidence)
    else:
        a = {**graph, "withheldSurfaceCrests": []}
        b = {**graph["reviewCrests"], "withheldSurfaceCrests": []}
    return {**a, "reviewCrests": b, "version": VERSION, "checkpointSha256": digest(REGISTRATION)}

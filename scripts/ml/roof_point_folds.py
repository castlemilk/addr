"""Refine machine-drawn roof crests using the two measured roof faces in an earlier laser flight."""

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString

from . import fold_retrace
from . import roof_line_continuity as geometry
from . import roof_verified_ridges as parent

VERSION = "point-verified-folds-v21"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
SOURCES = set(parent.v20.SOURCES) | {"heightCheckedRidge"}


@dataclass(frozen=True)
class Section:
    offset: float
    grade: float
    left: float
    right: float
    residual: float
    gain: float
    count: int

    def record(self):
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in vars(self).items()}


def coordinates(xyz, segment, width):
    u, length = geometry.unit(segment)
    if not len(xyz) or length < 1.45:
        return None
    origin = segment.mean(axis=0)
    delta = xyz[:, :2] - origin
    n = np.array([-u[1], u[0]])
    s, d = delta @ u, delta @ n
    keep = (abs(s) <= 0.45 * length) & (abs(d) <= width)
    if keep.sum() < 32:
        return None
    return s[keep], d[keep], xyz[keep, 2], length


def fit(xyz, segment, width=1.45, search=0.72):
    """Fit adjoining facets with a shared longitudinal grade. Check support on both sides and ends."""
    data = coordinates(xyz, segment, width)
    if data is None:
        return None
    s, d, z, length = data
    z = z - np.median(z)
    plane = np.column_stack((np.ones(len(s)), s, d))
    simple = z - plane @ np.linalg.lstsq(plane, z, rcond=None)[0]
    plane_loss = np.quantile(abs(simple), 0.75)
    best = None
    for centre in np.arange(-search, search + 0.011, 0.08):
        sides = d - centre
        if (
            min(
                ((sides < -0.15) & (s < 0)).sum(),
                ((sides > 0.15) & (s < 0)).sum(),
                ((sides < -0.15) & (s > 0)).sum(),
                ((sides > 0.15) & (s > 0)).sum(),
            )
            < 4
        ):
            continue
        design = np.column_stack((plane[:, :2], np.minimum(sides, 0), np.maximum(sides, 0)))
        coeff = np.linalg.lstsq(design, z, rcond=None)[0]
        residual = abs(z - design @ coeff)
        keep = residual <= max(0.08, 2 * np.median(residual))
        if keep.sum() < 24:
            continue
        coeff = np.linalg.lstsq(design[keep], z[keep], rcond=None)[0]
        err = abs(z - design @ coeff)
        loss = float(np.quantile(err, 0.80))
        if best is None or loss < best.residual:
            # Four lengthwise intervals must have returns on each facet.
            t = np.clip(((s / length + 0.45) / 0.9 * 4).astype(int), 0, 3)
            if any(len(np.unique(t[(sign * sides > 0.10) & keep])) < 4 for sign in (-1, 1)):
                continue
            best = Section(
                float(centre),
                float(coeff[1]),
                float(coeff[2]),
                float(coeff[3]),
                loss,
                float(plane_loss - loss),
                len(s),
            )
    return best


def crest(p, residual):
    return p and p.left >= 0.16 and p.right <= -0.16 and p.residual <= residual and p.gain >= 0.042


def label(section, policy):
    if (
        not crest(section, policy["faceResidualM"])
        or abs(section.offset) > policy["axisToleranceM"]
    ):
        return None
    grade = abs(section.grade)
    if grade <= policy["ridgeMaxGrade"]:
        return "ridge"
    if grade >= policy["hipMinGrade"]:
        return "hip"
    return None


def same_crown(xyz, short, long, roof, g, policy):
    band = geometry.overlap(long, short, 1)
    if band is None:
        return None
    a, b, n = band
    separation = abs(float((a[2] - b[2]) @ n))
    if separation < 0.32 or not roof.covers(LineString([a[2] / g, b[2] / g])):
        return None
    axis, length = geometry.unit(long)
    span = (short - long[0]) @ axis
    lo, hi = max(0.0, min(span)), min(length, max(span))
    if hi - lo < 0.76 * np.linalg.norm(short[1] - short[0]):
        return None
    segment = long[0] + np.array([lo, hi])[:, None] * axis
    normal = np.array([-axis[1], axis[0]])
    other_offset = float((b[2] - a[2]) @ normal)
    breadth = abs(other_offset) + 0.95
    surface = fit(xyz, segment, width=breadth, search=0.80)
    if not crest(surface, policy["pairResidualM"]) or abs(surface.grade) > policy["ridgeMaxGrade"]:
        return None
    # The long axis must be closer to the measured peak. A smooth shared
    # cross-section must explain both predicted crests and the space between.
    if (
        abs(surface.offset) > 0.56
        or abs(other_offset - surface.offset) <= abs(surface.offset) + 0.22
    ):
        return None
    s, d, z, _ = coordinates(xyz, segment, breadth)
    q = z - s * surface.grade
    h = (
        q
        - surface.left * np.minimum(d - surface.offset, 0)
        - surface.right * np.maximum(d - surface.offset, 0)
    )
    h -= np.median(h)
    cuts = np.linspace(
        min(other_offset, surface.offset) - 0.22, max(other_offset, surface.offset) + 0.22, 6
    )
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        inside = (d >= low) & (d < high)
        if inside.sum() < 3 or abs(np.median(h[inside])) > policy["pairResidualM"]:
            return None
    return dict(**surface.record(), separationM=round(separation, 3))


def centre_survivor(lines, ident, roof, g, points, native, apexes, policy):
    row = lines[ident]
    if row.get("source") not in SOURCES | {"pointVerifiedCrest"}:
        return []
    p = np.asarray(row["points"]) * g
    u, length = geometry.unit(p)
    n = np.array([-u[1], u[0]])
    mid = p.mean(axis=0)
    samples = [fit(points, seg) for seg in (p, np.array([p[0], mid]), np.array([mid, p[1]]))]
    if any(
        not crest(f, policy["faceResidualM"]) or abs(f.grade) > policy["ridgeMaxGrade"]
        for f in samples
    ):
        return []
    offsets = [f.offset for f in samples]
    shift = float(np.median(offsets))
    if np.ptp(offsets) > 0.17 or not 0.20 <= abs(shift) <= 0.60:
        return []
    delta = n * shift
    # The present aerial must show a line along most of the measured crown.
    for optical in native:
        u2, _ = geometry.unit(optical)
        if abs(u @ u2) < 0.99:
            continue
        rel = optical - p[0]
        lo, hi = np.sort(rel @ u)
        span = min(length, hi) - max(0, lo)
        across = rel @ n
        if (
            span >= 0.70 * length
            and np.max(abs(across - shift)) < 0.30
            and abs(np.mean(across)) > abs(shift) * 0.65
        ):
            break
    else:
        return []
    if any(np.min(np.linalg.norm(p - np.asarray(a["point"]) * g, axis=1)) < 0.18 for a in apexes):
        return []
    updates = []
    for r in lines.values():
        q = np.asarray(r["points"]) * g
        attached = np.linalg.norm(q[:, None] - p, axis=2).min(axis=1) <= 0.10
        if not attached.any():
            continue
        if r.get("source") not in SOURCES | {"pointVerifiedCrest"}:
            return []
        moved = q + attached[:, None] * delta
        if not roof.covers(LineString(moved / g)) or abs(
            geometry.unit(q)[0] @ geometry.unit(moved)[0]
        ) < np.cos(np.deg2rad(7)):
            return []
        if any(
            geometry.overlap(moved, np.asarray(o["points"]) * g, 1) is not None
            and geometry.overlap(q, np.asarray(o["points"]) * g, 1) is None
            for o in lines.values()
            if o["id"] != r["id"] and o["kind"] == r["kind"]
        ):
            return []
        after = {**r, "points": np.round(moved / g, 4).tolist()}
        updates.append(
            dict(
                method="centre_ridge" if r["id"] == ident else "join_crest_endpoint",
                before=r,
                after=after,
                kept=ident,
                shiftM=round(abs(shift), 3),
            )
        )
    for edit in updates:
        lines[edit["after"]["id"]] = edit["after"]
    return updates


def refine(graph, roof, g, xyz, policy, photo=None):
    supplied = xyz is not None and len(xyz) > 0
    points = np.asarray(xyz, float) if supplied else np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite building returns in registered metres")
    points = points[contains_xy(roof.buffer(0.08 / g), points[:, 0] / g, points[:, 1] / g)]
    sections = {}
    bands = {}
    native = None

    def layer(tier):
        nonlocal native
        lines = {r["id"]: r for r in tier["lines"]}
        if len(lines) != len(tier["lines"]):
            raise ValueError("Roof line IDs must be unique within a drawing")
        edits = []
        if supplied:
            for ident, row in tuple(lines.items()):
                if row.get("source") not in SOURCES or row["kind"] not in ("ridge", "hip"):
                    continue
                p = np.asarray(row["points"], float) * g
                key = p.tobytes()
                if key not in sections:
                    sections[key] = fit(points, p)
                section = sections[key]
                kind = label(section, policy)
                if kind and kind != row["kind"]:
                    # Changing the type must not create another stroke over a neighbouring axis.
                    if any(
                        r["kind"] == kind
                        and geometry.overlap(p, np.asarray(r["points"]) * g, 1) is not None
                        for r in lines.values()
                    ):
                        continue
                    lines[ident] = {**row, "kind": kind, "source": "pointVerifiedCrest"}
                    edits.append(
                        dict(
                            method="retype", before=row, after=lines[ident], faces=section.record()
                        )
                    )
            ridges = sorted(
                (r for r in lines.values() if r["kind"] == "ridge"),
                key=lambda r: -geometry.unit(np.asarray(r["points"]))[1],
            )
            for long, short in combinations(ridges, 2):
                if (
                    long["id"] not in lines
                    or short["id"] not in lines
                    or short.get("source") not in SOURCES | {"pointVerifiedCrest"}
                ):
                    continue
                a, b = np.asarray(long["points"]) * g, np.asarray(short["points"]) * g
                if geometry.unit(b)[1] > policy["maxParallelLengthRatio"] * geometry.unit(a)[1]:
                    continue
                key = (a.tobytes(), b.tobytes())
                if key not in bands:
                    bands[key] = same_crown(points, b, a, roof, g, policy)
                if bands[key]:
                    del lines[short["id"]]
                    edits.append(
                        dict(
                            method="remove_parallel",
                            before=short,
                            after=None,
                            kept=long["id"],
                            faces=bands[key],
                        )
                    )
        kept = dict.fromkeys(e["kept"] for e in edits if e["method"] == "remove_parallel")
        if kept and photo is not None:
            if native is None:
                native = fold_retrace.extract(photo, roof, g)[0] * g
            for ident in kept:
                if ident in lines:
                    edits.extend(
                        centre_survivor(
                            lines, ident, roof, g, points, native, tier["apexes"], policy
                        )
                    )
        touched = {e["before"]["id"] for e in edits}
        result = dict(tier, lines=list(lines.values()), pointPlaneEdits=edits)
        if touched:
            for k in ("parallelChecks", "disputedPairs"):
                if k in result:
                    result[k] = [r for r in result[k] if not touched.intersection(r["lines"])]
            if "parallelResolutions" in result:
                result["parallelResolutions"] = [
                    r
                    for r in result["parallelResolutions"]
                    if r["kept"] in lines and r["withdrawn"] not in lines
                ]
        return result

    return {
        **layer(graph),
        "reviewCrests": layer(graph["reviewCrests"]),
        "pointEvidence": "registered_building_returns" if supplied else "no_registered_returns",
    }


@lru_cache(maxsize=2)
def release(raw, parent_raw):
    sha = parent.v20.parent.model.pair_model.sha
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["parent"] != sha(parent_raw)
        or card["code"] != sha(Path(__file__).read_bytes())
    ):
        raise ValueError("Point-verified roof model or its parent has changed")
    return card, sha(raw)


def apply(graph, roof, g, xyz=None, photo=None):
    card, signature = release(REGISTRATION.read_bytes(), parent.REGISTRATION.read_bytes())
    if graph["checkpointSha256"] != card["parent"]:
        raise ValueError("Incompatible roof graph for point verification")
    return {
        **refine(graph, roof, g, xyz, card["policy"], photo),
        "version": VERSION,
        "checkpointSha256": signature,
    }


def predict(photo, roof, g, surface=None, xyz=None):
    return apply(parent.predict(photo, roof, g, surface), roof, g, xyz, photo)

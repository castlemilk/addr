"""Resolve weak photographed ridge sections on stepped roofs with a registered height surface."""

import io
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from shapely import contains_xy
from shapely.geometry import Point

from . import roof_stepped_ridges as parent

VERSION = "height-checked-ridges-v20"
REGISTRATION = parent.REGISTRATION.with_name("height-checked-ridges-v20.json")
HEIGHT_FEATURES = (
    "valid",
    "span",
    "level_grade",
    "residual",
    "rise_low",
    "rise_high",
    "bend",
    "convex",
    "planar",
    "concave",
    "height_scatter",
    "inner_rise",
    "near_grade",
    "far_grade",
)
FEATURES = (
    *HEIGHT_FEATURES,
    "length_m",
    "axis_error",
    "near_eave_m",
    "far_eave_m",
    "mid_eave_m",
    "centred",
    "contrast",
    "peak_ratio",
    "polarity",
    "weakest_contrast",
)
SOURCES = parent.model.pair_model.SOURCES
T = np.linspace(0.12, 0.88, 11)


@dataclass
class Surface:
    """North-up one-metre surface and terrain. Offset maps aerial corner metres to laser cell centres."""

    dsm: np.ndarray
    terrain: np.ndarray
    offset: np.ndarray
    gsd: float
    source: str

    def __post_init__(self):
        self.offset = np.asarray(self.offset, float)
        if (
            self.dsm.ndim != 2
            or self.dsm.shape != self.terrain.shape
            or self.offset.shape != (2,)
            or not np.isfinite(self.offset).all()
            or not 0.04 <= self.gsd <= 0.5
            or not self.source
        ):
            raise ValueError("Invalid registered height evidence")


def height_features(surface, roof, lines):
    """Measure both roof-face drops and the grade along each photographed seam."""
    p = np.asarray(lines, float).reshape(-1, 2, 2)
    out = np.zeros((len(p), len(HEIGHT_FEATURES)))
    if not len(p):
        return out
    delta = p[:, 1] - p[:, 0]
    sizes = np.linalg.norm(delta, axis=1)
    normals = np.stack((-delta[:, 1], delta[:, 0]), axis=1) / np.maximum(sizes[:, None], 1e-9)
    g = surface.gsd
    stations = p[:, :1] + T[None, :, None] * delta[:, None]
    sites = (
        stations[:, :, None, :]
        + np.array([-2.25, -1, 0, 1, 2.25])[None, None, :, None] * normals[:, None, None, :] / g
    )
    inside = contains_xy(roof, sites[..., 0], sites[..., 1])
    pos = (sites + 0.5) * g + surface.offset
    coords = np.stack([pos[..., 1], pos[..., 0]])

    def sample(raster):
        return map_coordinates(
            raster, coords, order=1, mode="constant", cval=np.nan, prefilter=False
        )

    height = sample(surface.dsm)
    clear = height - sample(surface.terrain)
    good = (inside & np.isfinite(clear) & (clear > 1.8) & (clear < 35)).all(axis=2)
    for i in np.flatnonzero((good.sum(1) >= 4) & (sizes * g >= 1.65)):
        ok = good[i]
        t = T[ok]
        along = (t - t.mean()) * sizes[i] * g
        z = height[i, ok].astype(float)
        center = z[:, 2]
        grade = (along @ (center - center.mean())) / max(along @ along, 1e-9)
        slopes = (center[:, None] - z[:, [0, 4]]) / 2.25
        left, right = slopes.T
        low, high = sorted(np.median(slopes, axis=0))
        bend = left + right
        halves = np.array_split(np.arange(len(center)), 2)

        def local_grade(j, along=along, center=center):
            s = along[j]
            d = center[j]
            return abs(
                float((s - s.mean()) @ (d - d.mean()) / max(np.sum((s - s.mean()) ** 2), 1e-9))
            )

        grades = sorted(local_grade(j) for j in halves)
        out[i] = [
            ok.mean(),
            np.ptp(t) / np.ptp(T),
            abs(grade),
            np.max(abs(center - center.mean() - along * grade)),
            low,
            high,
            np.median(bend),
            np.mean((bend > 0.18) & (slopes.min(1) > 0.018)),
            np.mean(abs(bend) < 0.14),
            np.mean(bend < -0.18),
            np.percentile(abs(bend - np.median(bend)), 80),
            np.median(center - (z[:, 1] + z[:, 3]) / 2),
            *grades,
        ]
    return out


def features(frame, surface, points):
    heights = height_features(surface, frame.roof, points)
    if not len(points):
        return np.empty((0, len(FEATURES)))
    ring = np.asarray(frame.roof.exterior.coords)
    edge = np.diff(ring, axis=0)
    main = (
        np.angle(
            np.sum(np.linalg.norm(edge, axis=1) * np.exp(4j * np.arctan2(edge[:, 1], edge[:, 0])))
        )
        / 4
    )
    out = []
    for p, fx in zip(points, heights, strict=True):
        u, length = parent.unit(p)
        e = sorted(frame.roof.boundary.distance(Point(v)) * frame.g for v in p)
        centre = frame.roof.boundary.distance(Point(p.mean(0))) * frame.g
        optical = parent.model.optical.profile(frame, p)
        out.append(
            [
                *fx,
                length * frame.g,
                abs(np.sin(2 * (np.arctan2(u[1], u[0]) - main))),
                *e,
                centre,
                *optical,
            ]
        )
    return np.array(out)


def coherent(f):
    return (
        f["valid"] >= 0.45
        and f["span"] >= 0.42
        and f["level_grade"] <= 0.13
        and f["residual"] <= 0.44
        and f["rise_low"] >= 0.035
        and f["bend"] >= 0.21
        and f["convex"] >= 0.52
        and f["height_scatter"] <= 0.25
        and f["axis_error"] < 0.42
        and f["mid_eave_m"] >= 0.85
        and f["contrast"] >= 0.031
    )


def geometrically_close(a, b, g, band=0.75):
    u, la = parent.unit(a)
    v, lb = parent.unit(b)
    if abs(u @ v) < 0.96:
        return False
    # Evaluate separation only where both traces lie along the same roof section.
    ordered = np.sort((b - a[0]) @ u)
    lo, hi = max(0.0, ordered[0]), min(la, ordered[1])
    if (hi - lo) * g < 0.65 or hi - lo < 0.46 * min(la, lb):
        return False
    sample = a[0] + np.array([lo, hi])[:, None] * u
    return np.max(abs(parent.offsets(sample, b, g))) <= band


def geometry_key(row):
    return row["id"], tuple(np.asarray(row["points"], float).ravel())


def prepare(frame, surface, graph):
    native = frame.transverse[0]
    by = {geometry_key(r): r for tier in (graph, graph["reviewCrests"]) for r in tier["lines"]}
    rows = list(by.values())
    points = np.asarray([*native, *(r["points"] for r in rows)], float).reshape(-1, 2, 2)
    fx = features(frame, surface, points)
    return (
        native,
        fx[: len(native)],
        {geometry_key(r): v for r, v in zip(rows, fx[len(native) :], strict=True)},
    )


def describe(x):
    return dict(zip(FEATURES, x, strict=True))


def actions(frame, bank, graph, evidence, forest, policy):
    native, fx, by = bank
    if not len(native):
        return []
    probabilities = parent.model.forest_score(fx, forest, True)
    old = {r["id"]: r for r in graph["lines"]}
    wide = {r["id"]: r for r in evidence["lines"]}
    # The review drawing can expose an independent nearby crest or a signed mark.
    all_rows = {geometry_key(r): r for r in [*wide.values(), *old.values()]}
    proposals = []
    for i in np.argsort(-probabilities, kind="stable"):
        p = native[i]
        q = float(probabilities[i])
        f = describe(fx[i])
        if q < policy["ridge"] or not coherent(f):
            continue
        neighbours = [
            r for r in all_rows.values() if geometrically_close(p, np.asarray(r["points"]), frame.g)
        ]
        if any(r.get("source") not in SOURCES or r["kind"] == "valley" for r in neighbours):
            continue
        ridges = [r for r in neighbours if r["kind"] == "ridge"]
        if ridges:
            # Keep existing continuous ridge identities. A small endpoint adjustment is justified
            # only on the same photographed section with no separate ridge or overlapping hip.
            if len(neighbours) != 1 or ridges[0]["id"] not in old:
                continue
            r = ridges[0]
            line = np.asarray(r["points"])
            u, span = parent.unit(line)
            axis = parent.model.oriented(p, u).copy()
            dist = np.linalg.norm(axis - line, axis=1) * frame.g
            if (
                abs(u @ parent.unit(p)[0]) < 0.991
                or dist.max() > 0.52
                or parent.unit(p)[1] * frame.g < span * frame.g + 0.14
            ):
                continue
            if q < policy["align"] or f["centred"] < 0.60:
                continue
            for j, point in enumerate(line):
                if any(
                    n["id"] != r["id"]
                    and np.linalg.norm(np.asarray(n["points"]) - point, axis=1).min() * frame.g
                    <= 0.08
                    for n in all_rows.values()
                ):
                    axis[j] = point
            if parent.unit(axis)[1] * frame.g < span * frame.g + 0.08:
                continue
            proposals.append((q, "align", r["id"], axis))
        else:
            hips = [r for r in neighbours if r["kind"] == "hip"]
            if len(hips) > 1:
                continue
            if hips:
                r = hips[0]
                k = r["id"]
                # An independently sloping hip is a distinct structure. A ridge retype must
                # be nearly collinear and cover enough of the old feature to preserve identity.
                if k not in old or geometry_key(old[k]) != geometry_key(r):
                    continue
                original = describe(by[geometry_key(r)])
                line = np.asarray(r["points"])
                span = parent.unit(line)[1]
                if (
                    abs(parent.unit(p)[0] @ parent.unit(line)[0]) < 0.982
                    or parent.span_in(p, line) < 0.55 * span
                ):
                    continue
                if (
                    original["valid"] >= 0.5
                    and original["level_grade"] > 0.145
                    and original["convex"] >= 0.55
                ):
                    continue
                proposals.append((q, "retype", k, p))
            elif q >= policy["add"]:
                # Do not draw a second physical line parallel to an existing fold of any type.
                proposals.append((q, "add", None, p))
    chosen = []
    used = set()
    drawn = []
    for q, method, key, p in proposals:
        if key in used or any(
            parent.duplicate(p, a, frame.g) or geometrically_close(p, a, frame.g) for a in drawn
        ):
            continue
        if any(
            r["id"] != key and parent.duplicate(p, np.asarray(r["points"]), frame.g)
            for r in all_rows.values()
        ):
            continue
        chosen.append((method, key, p, q))
        drawn.append(p)
        if key:
            used.add(key)
    # Wing geometry sometimes carries a ridge past a hip junction and down a roof face.
    # Remove only a model extension with independent downhill heights and no visible cap along it.
    for key, r in old.items():
        if key in used or r["kind"] != "ridge" or r.get("source") != "learnedWingRidge":
            continue
        p = np.asarray(r["points"])
        f = describe(by[geometry_key(r)])
        if (
            f["valid"] < 0.45
            or f["span"] < 0.40
            or f["level_grade"] < policy["downhill"]
            or f["residual"] > 0.38
        ):
            continue
        # A short bright eave seam on the downhill end does not establish a level crest.
        # A long parallel observation or a shorter independently level section still vetoes removal.
        if any(
            geometrically_close(p, v, frame.g, 0.5)
            and (
                parent.span_in(v, p) >= 0.55 * parent.unit(p)[1]
                or coherent(describe(fv))
                or f["near_grade"] < 0.16
                or f["residual"] > 0.20
            )
            for v, fv in zip(native, fx, strict=True)
        ):
            continue
        if any(
            n["id"] != key
            and n.get("source") not in SOURCES
            and geometrically_close(p, np.asarray(n["points"]), frame.g)
            for n in wide.values()
        ):
            continue
        chosen.append(("withdraw", key, None, None))
    return chosen


def update(tier, decisions):
    rows = {r["id"]: r for r in tier["lines"]}
    edits = []
    for method, ident, p, score in decisions:
        before = rows.get(ident)
        if method == "withdraw":
            del rows[ident]
            after = None
        else:
            if ident is None:
                canonical = min(tuple(np.round(p, 4).flat), tuple(np.round(p[::-1], 4).flat))
                ident = (
                    "height-ridge-"
                    + parent.model.pair_model.sha(np.asarray(canonical, dtype="<f8").tobytes())[:12]
                )
                if ident in rows:
                    raise ValueError("Ridge ID collision")
            if before:
                p = parent.model.oriented(p, parent.unit(np.asarray(before["points"]))[0])
            after = dict(
                id=ident,
                kind="ridge",
                source="heightCheckedRidge",
                points=np.round(p, 4).tolist(),
                score=round(score, 6),
            )
            rows[ident] = after
        edits.append(dict(method=method, before=before, after=after))
    touched = {e["before"]["id"] for e in edits if e["before"]}
    return {
        **tier,
        "lines": list(rows.values()),
        "heightRidgeEdits": edits,
        "parallelChecks": [
            r for r in tier.get("parallelChecks", []) if not touched.intersection(r["lines"])
        ],
        "disputedPairs": [
            r for r in tier.get("disputedPairs", []) if not touched.intersection(r["lines"])
        ],
        "parallelResolutions": [
            r
            for r in tier.get("parallelResolutions", [])
            if r["kept"] in rows and r["withdrawn"] not in rows
        ],
    }


def refine(photo, roof, g, base, surface, forest, policy):
    tiers = [base, base["reviewCrests"]]
    groups = parent.eave_groups(roof, g)
    if surface is None:
        status = "no_registered_heights"
    elif abs(surface.gsd - g) > 1e-8:
        raise ValueError("Aerial and laser scale differ")
    elif not groups or any(t.get("wingRidgeEdits") for t in tiers):
        status = "existing_drawing"
    else:
        frame = parent.model.optical.Aerial(photo, roof, g)
        bank = prepare(frame, surface, base)
        tiers = [
            update(t, actions(frame, bank, t, base["reviewCrests"], forest, policy)) for t in tiers
        ]
        status = "height_checked"
    return {
        **tiers[0],
        "heightRidgeEdits": tiers[0].get("heightRidgeEdits", []),
        "reviewCrests": {**tiers[1], "heightRidgeEdits": tiers[1].get("heightRidgeEdits", [])},
        "heightEvidence": dict(status=status, source=surface.source if surface else None),
    }


@lru_cache(maxsize=2)
def release(raw, old):
    card = json.loads(raw)
    sha = parent.model.pair_model.sha
    if (
        card["version"] != VERSION
        or card["parent"] != sha(old)
        or card["code"] != sha(Path(__file__).read_bytes())
        or card["features"] != list(FEATURES)
    ):
        raise ValueError("Ridge release differs from the frozen model")
    weights = REGISTRATION.with_name(card["weightsFile"]).read_bytes()
    if sha(weights) != card["weights"]:
        raise ValueError("Height ridge weights changed")
    with np.load(io.BytesIO(weights), allow_pickle=False) as w:
        return card, dict(w), sha(raw)


def predict(photo, roof, g, surface=None):
    card, forest, sig = release(REGISTRATION.read_bytes(), parent.REGISTRATION.read_bytes())
    base = parent.predict(photo, roof, g)
    if base["checkpointSha256"] != card["parent"]:
        raise ValueError("Parent ridge model changed")
    return {
        **refine(photo, roof, g, base, surface, forest, card["policy"]),
        "version": VERSION,
        "checkpointSha256": sig,
    }

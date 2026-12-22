"""Score native roof-wing traces with directly edited ridge, hip and summit weight vectors."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point

from . import direct_roof_crests as v9
from . import direct_valley_inference as valley
from . import fold_retrace
from . import valley_branches as geometry
from .direct_valleys import inputs, roof_chip

REGISTRATION = v9.REGISTRATION.with_name("direct-roof-crests-v10.json")
ROWS = (1, 9, 16)
KINDS = ("ridge", "hip", "apex")
STATIONS = np.linspace(0.06, 0.94, 13)


def hidden(chip, engine):
    """Register the last 28 image features over the same eight views as the original heat outputs."""
    variants = []
    for trans, fy, fx in valley.VIEWS:
        other = chip.swapaxes(0, 1) if trans else chip
        variants.append(other[:: -1 if fy else 1, :: -1 if fx else 1])
    batch = engine.run(["features"], {"roof": inputs(variants)})[0]
    views = []
    for fmap, (trans, fy, fx) in zip(batch, valley.VIEWS, strict=True):
        a = fmap[:, :: -1 if fy else 1, :: -1 if fx else 1]
        views.append(a.swapaxes(1, 2) if trans else a)
    return np.mean(views, axis=0)


def wing_axes(roof, outline, g):
    ring = np.asarray(outline.exterior.coords)
    start = ring[:-1]
    delta = np.diff(ring, axis=0)
    length = np.linalg.norm(delta, axis=1)
    axis = delta / np.maximum(length[:, None], 1e-6)
    take = np.flatnonzero(length * g >= 2.0)
    take = take[np.argsort(-length[take], kind="stable")[:32]]
    result = []
    for n, i in enumerate(take):
        u = axis[i]
        normal = np.array([-u[1], u[0]])
        for j in take[n + 1 :]:
            if u @ axis[j] > -0.967:
                continue
            other = ring[j : j + 2] - start[i]
            span = other @ u
            width = float(other.mean(axis=0) @ normal)
            lo, hi = max(0, span.min()), min(length[i], span.max())
            if (hi - lo) * g < 2 or not 2 <= abs(width) * g <= 19:
                continue
            mid = start[i] + width * normal / 2
            segment = mid + np.array([lo, hi])[:, None] * u
            centre = segment.mean(axis=0)
            if not roof.covers(Point(centre)):
                continue
            result.append(segment)
            # A gabled wing may extend past the shared length of its two side eaves.
            limit = 1.5 * (hi - lo) + abs(width)
            cross = LineString([centre - limit * u, centre + limit * u]).intersection(roof)
            for part in getattr(cross, "geoms", (cross,)):
                if part.geom_type == "LineString" and part.distance(Point(centre)) * g < 0.01:
                    full = np.array([part.coords[0], part.coords[-1]])
                    result.extend(
                        [full, np.stack((segment[0], full[1])), np.stack((full[0], segment[1]))]
                    )
    return np.asarray(result).reshape(-1, 2, 2)


def proposals(photo, roof, g):
    outline, _, _, _ = geometry._outline(roof, g)
    origin = np.asarray(roof.bounds[:2])
    skeleton = geometry._skeleton(outline, origin, g)
    axes = wing_axes(roof, outline, g)
    optics, _ = fold_retrace.extract(photo, roof, g)
    banks = (axes, skeleton, optics)
    lines = np.concatenate(banks)
    groups = np.repeat(np.arange(3), [len(b) for b in banks])
    lines, groups = geometry._unique(lines, groups, g)
    if len(lines):
        lens = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) * g
        ok = (lens >= 1.25) & shapely.covers(roof.buffer(0.045 / g), shapely.linestrings(lines))
        lines, groups = lines[ok], groups[ok]
    return lines, groups


def sampled(fmap, positions, origin, step):
    coords = ((positions - origin) / step - 0.5) / 2
    return np.stack([valley.sample(channel, coords) for channel in fmap], axis=-1)


def evidence(photo, roof, g, engine):
    if not roof.is_valid:
        roof = roof.buffer(0)
    if roof.geom_type != "Polygon" or roof.is_empty:
        return (), ()
    chip, origin, step = roof_chip(photo, roof, g)
    fmap = hidden(chip, engine)
    lines, source = proposals(photo, roof, g)
    if not len(lines):
        return (), ()
    v = lines[:, 1] - lines[:, 0]
    ln = np.linalg.norm(v, axis=1)
    tangent = v / ln[:, None]
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=-1)
    stations = lines[:, :1] + v[:, None] * STATIONS[None, :, None]
    h = sampled(fmap, stations, origin, step).mean(axis=1)
    x0, y0 = np.floor(np.array(roof.bounds[:2]) - 3 / g).astype(int)
    right, bottom = np.ceil(np.array(roof.bounds[2:]) + 3 / g).astype(int)
    gray = (
        cv2.cvtColor(
            np.array(photo.crop((x0, y0, right, bottom)).convert("RGB")), cv2.COLOR_RGB2GRAY
        ).astype("f")
        / 255
    )
    native = stations - np.array([x0, y0])
    values = [
        valley.sample(gray, native + normal[:, None] * offset / g)
        for offset in (-0.85, -0.3, 0, 0.3, 0.85)
    ]
    a, b, c, d, e = values
    seam = np.abs(c - (b + d) / 2)
    profile = [
        np.abs(a - e).mean(1),
        np.abs(a - e).mean(1) - np.abs((a - e).mean(1)),
        seam.mean(1),
        np.abs(b - d).mean(1),
        np.abs((c - (b + d) / 2).mean(1)),
        np.abs(a - e).std(1),
    ]
    ends = lines.reshape(-1, 2)
    boundary = shapely.distance(shapely.points(ends), roof.boundary).reshape(-1, 2) * g
    # Ridge ends typically meet other folds. Hip ends tend to meet one eave and one interior junction.
    ctx = np.column_stack(
        [
            *(source == k for k in range(3)),
            np.log1p(ln * g),
            np.log1p(boundary.min(1)),
            np.log1p(boundary.max(1)),
            *profile,
        ]
    )
    nodes = np.unique(np.round(ends, 3), axis=0)
    dists = shapely.distance(shapely.points(nodes), roof.boundary) * g
    neighbours = np.linalg.norm((nodes[:, None] - ends[None, :]) * g, axis=2) < 0.68
    ridge_ends = np.repeat(source == 0, 2)
    skeleton_ends = np.repeat(source == 1, 2)
    counts = neighbours.reshape(len(nodes), len(lines), 2).any(-1)
    longest = np.max(counts * (ln * g)[None, :], axis=1)
    near = np.stack(
        [
            valley.sample(gray, nodes - np.array([x0, y0]) + offset / g)
            for offset in (
                np.array([0, 0]),
                np.array([0.45, 0]),
                np.array([-0.45, 0]),
                np.array([0, 0.45]),
                np.array([0, -0.45]),
            )
        ]
    )
    ptctx = np.column_stack(
        [
            np.log1p(dists),
            np.log1p(counts.sum(1)),
            np.log1p(neighbours[:, ridge_ends].sum(1)),
            np.log1p(neighbours[:, skeleton_ends].sum(1)),
            np.log1p(longest),
            near.std(0),
        ]
    )
    pts = sampled(fmap, nodes, origin, step)
    return (lines, h.astype("f"), ctx.astype("f")), (nodes, pts.astype("f"), ptctx.astype("f"))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -24, 24)))


def corrections(data, params):
    line_data, p = data
    if not line_data:
        return {k: [] for k in KINDS}
    out = {}
    for i, k in enumerate(KINDS):
        points, h, context = p if k == "apex" else line_data
        a = context.shape[1]
        logits = h @ params["head"][i] + params["bias"][i] + context @ params["context"][i, :a]
        scores = sigmoid(logits)
        out[k] = [(float(scores[z]), points[z]) for z in np.argsort(-scores, kind="stable")]
    return out


def extend(base, raw, thresholds, g):
    lines = list(base["lines"])
    apexes = list(base["apexes"])
    occupied = [np.asarray(row["points"]) for row in lines]
    candidates = sorted(
        ((s, k, p) for k in KINDS[:2] for s, p in raw[k] if s >= thresholds[k]), key=lambda e: -e[0]
    )
    for s, k, p in candidates:
        if any(valley.duplicate(p, old, g) for old in occupied):
            continue
        lines.append(
            dict(
                id=f"detail-{k}-{len(lines) + 1}",
                kind=k,
                score=round(s, 6),
                source="editedRoofCrestWeights",
                points=p.round(4).tolist(),
            )
        )
        occupied.append(p)
    for s, p in raw["apex"]:
        if s < thresholds["apex"]:
            break
        if all(np.linalg.norm(p - r["point"]) * g >= 0.8 for r in apexes):
            apexes.append(
                dict(
                    id=f"detail-apex-{len(apexes) + 1}",
                    score=round(s, 6),
                    point=p.round(4).tolist(),
                )
            )
    return lines, apexes


def apex_pairs(before, added, g, radius):
    if not before or not added or not radius:
        return []
    orig = np.array([p["point"] for p in before])
    chosen = set()
    result = []
    for j, row in enumerate(added):
        p = np.asarray(row["point"])
        ds = np.linalg.norm(orig - p, axis=1) * g
        order = np.argsort(ds)
        i = int(order[0])
        if i in chosen or ds[i] > radius or (len(order) > 1 and ds[order[1]] - ds[i] < 0.3):
            continue
        result.append((i, j))
        chosen.add(i)
    return result


def correct_apex_positions(before, final, g, radius, weights, roof=None):
    if not before or len(before) == len(final) or not radius:
        return list(final)
    added = final[len(before) :]
    result = list(before)
    used = set()
    for i, j in apex_pairs(before, added, g, radius):
        start = np.asarray(before[i]["point"])
        end = np.asarray(added[j]["point"])
        point = weights[0] * start + weights[1] * end
        if roof is not None and not roof.covers(Point(point)):
            continue
        result[i] = {
            **before[i],
            "point": point.round(4).tolist(),
            "source": "editedSummitPosition",
        }
        used.add(j)
    return result + [p for j, p in enumerate(added) if j not in used]


def verified(card, file, checksum):
    path = REGISTRATION.with_name(card[file])
    if hashlib.sha256(path.read_bytes()).hexdigest() != card[checksum]:
        raise ValueError("Crest correction weights differ from their registration")
    return path


@lru_cache(maxsize=2)
def deployed(raw):
    card = json.loads(raw)
    if hashlib.sha256(v9.REGISTRATION.read_bytes()).hexdigest() != card["parentRegistrationSha256"]:
        raise ValueError("The parent detector has changed")
    engine = valley.session(verified(card, "encoderFile", "encoderSha256"))
    with np.load(verified(card, "weightsFile", "checkpointSha256"), allow_pickle=False) as archive:
        params = {k: archive[k] for k in ("head", "bias", "context")}
        params["position"] = (
            archive["position"] if "positionEdit" in card else np.array([1, 0], np.float32)
        )
    return engine, params, card


def drawings(base, measured, params, card, g, roof):
    raw = corrections(measured, params)
    lines, apexes = extend(base, raw, card["thresholds"], g)
    # Review the first fitted biases using the same image evidence and learned kernels.
    review_params = {
        **params,
        "bias": np.array([card["biasEdits"][k]["before"] for k in KINDS], dtype=np.float32),
    }
    review_lines, review_apexes = extend(
        base, corrections(measured, review_params), card["thresholds"], g
    )
    radius = card.get("positionEdit", {}).get("radius", 0)
    apexes = correct_apex_positions(base["apexes"], apexes, g, radius, params["position"], roof)
    review_apexes = correct_apex_positions(
        base["apexes"], review_apexes, g, radius, params["position"], roof
    )
    return dict(
        lines=lines, apexes=apexes, reviewCrests=dict(lines=review_lines, apexes=review_apexes)
    )


def predict(photo, roof, g):
    engine, params, card = deployed(REGISTRATION.read_bytes())
    result = drawings(
        v9.predict(photo, roof, g), evidence(photo, roof, g, engine), params, card, g, roof
    )
    return dict(
        version="direct-roof-crests-v10",
        checkpointSha256=card["checkpointSha256"],
        status="predicted" if result["lines"] or result["apexes"] else "no_supported_lines",
        **result,
        visibleSeams=[],
    )

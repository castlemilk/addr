"""Draw valleys where two roof faces measured by a surface-height raster slope into one seam."""

import json
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from shapely.geometry import LineString

from . import missing_valleys as raw

VERSION = "measured-valley-branches-v37.1"
CARD = raw.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def sample(z, xy):
    a = np.asarray(xy)
    return map_coordinates(
        z,
        np.stack([a[..., 1].ravel(), a[..., 0].ravel()]),
        order=1,
        mode="nearest",
        prefilter=False,
    ).reshape(a.shape[:-1])


def roof_patch(height, roof, g, origin, cell):
    """Crop the grid using the geographic tie point of the original aerial and roof footprint."""
    if not 0.12 <= cell <= 1.05:
        return None
    lo = np.floor((np.array(roof.bounds[:2]) - origin) * g / cell - 10 / cell).astype(int)
    hi = np.ceil((np.array(roof.bounds[2:]) - origin) * g / cell + 10 / cell).astype(int)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, height.shape[::-1])
    if (hi - lo < 6).any():
        return None
    z = np.asarray(height[lo[1] : hi[1], lo[0] : hi[0]], np.float32)
    ok = np.isfinite(z) & (z > -1000) & (z < 10000)
    if ok.mean() < 0.85:
        return None
    if not ok.all():
        z = z[tuple(distance_transform_edt(~ok, return_distances=False, return_indices=True))]
    z = z - np.median(z)
    ref = origin + lo * cell / g
    mask = np.zeros(z.shape, np.uint8)
    for j, ring in enumerate((roof.exterior, *roof.interiors)):
        p = np.rint((np.asarray(ring.coords) - ref) * (16 * g / cell)).astype(np.int32)
        cv2.fillPoly(mask, [p], 0 if j else 1, shift=4)
    if (mask & ~ok).sum() / max(1, mask.sum()) > 0.05:
        return None
    return z, mask, ref


def planes(z, mask, cell):
    smooth = gaussian_filter(z, 0.43 / cell)
    gy, gx = np.gradient(smooth, cell)
    dist = distance_transform_edt(mask) * cell
    good = (dist > 0.63) & (np.hypot(gx, gy) < 1.9)
    y, x = np.where(good)
    if len(x) < 10:
        return []
    feature = np.column_stack([x * cell, y * cell, np.ones(len(x))])
    h = z[y, x]
    slope = np.column_stack([gx[y, x], gy[y, x]])
    step = max(1, int(round(0.9 / cell)))
    seed = np.flatnonzero((x % step == 0) & (y % step == 0))
    if len(seed) < 4:
        seed = np.arange(len(x))
    if len(seed) > 260:
        seed = seed[np.linspace(0, len(seed) - 1, 260, dtype=int)]
    starts = np.column_stack([slope[seed], h[seed] - (feature[seed, :2] * slope[seed]).sum(1)])
    residual = abs(feature @ starts.T - h[:, None])
    fits = (
        (residual < 0.155)
        & (abs(slope[:, 0, None] - starts[:, 0]) < 0.52)
        & (abs(slope[:, 1, None] - starts[:, 1]) < 0.52)
    )
    left = np.ones(len(x), bool)
    result = []
    for _ in range(22):
        votes = fits[left].sum(0)
        pick = votes.argmax()
        if votes[pick] < max(6, int(1.45 / cell**2)):
            break
        keep = left & fits[:, pick]
        beta = starts[pick]
        for tol in (0.145, 0.115):
            block = feature[keep]
            if len(block) < 5 or np.linalg.matrix_rank(block) < 3:
                break
            beta = np.linalg.lstsq(block, h[keep], rcond=None)[0]
            keep = (
                left
                & (abs(feature @ beta - h) < tol)
                & (np.linalg.norm(slope - beta[:2], axis=1) < 0.51)
            )
        # Remove the initial votes too so a badly contaminated seed cannot repeat.
        left &= ~fits[:, pick]
        if keep.sum() < 5:
            continue
        left &= ~keep
        support = np.zeros(z.shape, np.uint8)
        support[y[keep], x[keep]] = 1
        if np.linalg.norm(beta[:2]) > 1.8:
            continue
        result.append(
            (beta, distance_transform_edt(1 - support).astype(np.float32) * cell, int(keep.sum()))
        )
    return result


def runs(mask):
    starts, ends = np.where(np.diff(np.r_[False, mask, False]))[0].reshape(-1, 2).T
    yield from zip(starts, ends, strict=True)


def intersections(z, mask, cell):
    patches = planes(z, mask, cell)
    res = []
    centre = np.array(z.shape[::-1]) * cell / 2
    reach = np.linalg.norm(np.array(z.shape) * cell) / 2 + 1
    positions = np.arange(-reach, reach, 0.22)
    for i, (a, ad, _) in enumerate(patches):
        for b, bd, _ in patches[:i]:
            delta = a - b
            size = np.linalg.norm(delta[:2])
            if not 0.18 < size < 2.5:
                continue
            n = delta[:2] / size
            u = np.array([-n[1], n[0]])
            mid = centre - n * (delta[:2] @ centre + delta[2]) / size
            xy = (mid + positions[:, None] * u) / cell
            inside = (
                (xy >= 1).all(1)
                & (xy < np.array(z.shape[::-1]) - 1).all(1)
                & (sample(mask.astype(np.float32), xy) > 0.55)
            )
            # A valley is the upper envelope of the two face planes.
            support = np.maximum(sample(ad, xy + 0.75 / cell * n), sample(bd, xy - 0.75 / cell * n))
            opposite = np.minimum(sample(ad, xy - 1.0 / cell * n), sample(bd, xy + 1.0 / cell * n))
            live = inside & (support < 1.03) & (opposite > 0.60)
            live = (
                cv2.morphologyEx(
                    live.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)
                )[:, 0].astype(bool)
                & inside
            )
            for start, end in runs(live):
                if (end - start) * 0.22 < 1.05:
                    continue
                line = xy[[start, end - 1]]
                res.append((line, True))
                # The plane footprints stop a little before some eaves and gable steps.
                if (end - start) * 0.22 > 2.35:
                    res.append(
                        (np.stack([line[0] + 0.35 * u / cell, line[1] - 0.35 * u / cell]), True)
                    )
                res.append((np.stack([line[0] - 0.42 * u / cell, line[1] + 0.42 * u / cell]), True))
    return res


def height_features(z, mask, p, cell, is_intersection):
    if not len(p):
        return np.empty((0, 0), np.float32)
    vector = p[:, 1] - p[:, 0]
    le = np.linalg.norm(vector, axis=1).clip(0.01)
    along = vector / le[:, None]
    normal = np.stack([-along[:, 1], along[:, 0]], 1)
    t = np.linspace(0.09, 0.91, 11)
    mid = p[:, 0, None] + t[None, :, None] * vector[:, None]
    h = sample(z, mid)

    def across(dist):
        return sample(z, mid + normal[:, None] * dist / cell)

    xs = [le * cell, is_intersection]
    for radius in (0.44, 0.8, 1.35, 2.0):
        left = (across(-radius) - h) / radius
        right = (across(radius) - h) / radius
        for v in (
            left + right,
            np.minimum(left, right),
            np.maximum(left, right),
            abs(left - right),
        ):
            xs += [np.mean(v, 1), np.quantile(v, 0.2, axis=1), np.quantile(v, 0.8, axis=1)]
        xs += [np.mean(np.minimum(left, right) > 0.075, 1), np.mean((left + right) > 0.29, 1)]
    grad = np.diff(h, axis=1) / (le[:, None] * cell * 0.082)
    xs += [abs(grad.mean(1)), grad.std(1), np.ptp(h, axis=1)]
    dist = distance_transform_edt(mask) * cell
    end = sample(dist, p)
    xs += [end.min(1), end.max(1), sample(dist, mid).mean(1)]
    # One coherent junction or eave should terminate each branch; the trough should weaken beyond it.
    for offset in (-0.65, 0.65):
        tips = p + np.stack([along, -along], 1) * offset / cell
        ht = sample(z, tips)
        bend = (
            sample(z, tips + normal[:, None] / cell) + sample(z, tips - normal[:, None] / cell)
        ) / 2 - ht
        xs += [bend.min(1), bend.max(1)]
    return np.nan_to_num(np.column_stack(xs)).astype(np.float32)


def features(height, roof, g, origin, cell, graph, earlier=()):
    patch = roof_patch(height, roof, g, np.asarray(origin), cell)
    if patch is None:
        return [], np.empty((0, 0), np.float32)
    z, mask, ref = patch
    opts = intersections(z, mask, cell)
    opts.extend(((np.asarray(p) - ref) * g / cell, False) for p in earlier)
    legal = roof.buffer(0.022 / g)
    out = []
    seen = set()
    for line, from_planes in opts:
        xy = line * cell / g + ref
        geom = LineString(xy)
        clipped = roof.intersection(geom) if not legal.covers(geom) else geom
        if (
            clipped.is_empty
            or clipped.geom_type != "LineString"
            or clipped.length * g < 1.05
            or clipped.length < 0.76 * geom.length
        ):
            continue
        xy = np.asarray(clipped.coords)[[0, -1]]
        key = tuple(sorted(map(tuple, np.rint(xy * g / 0.10).astype(int))))
        if key not in seen:
            seen.add(key)
            out.append(
                dict(
                    points=xy.tolist(),
                    source="measured face intersection"
                    if from_planes
                    else "height-checked earlier proposal",
                )
            )
    p = np.asarray([q["points"] for q in out]).reshape(-1, 2, 2)
    base = np.asarray([q["points"] for q in graph["lines"]]).reshape(-1, 2, 2)
    ok = ~raw.pairwise(p, base, g).any(1) & (raw.edge.affinity(p, base, g)[0][:, 3] == 0)
    opts = [q for q, yes in zip(out, ok, strict=True) if yes]
    features = height_features(
        z,
        mask,
        (p[ok] - ref) * g / cell,
        cell,
        np.asarray([q["source"] == "measured face intersection" for q in opts]),
    )
    return opts, features


def probabilities(x, weights):
    if not len(x):
        return np.empty(0)

    def predict(k):
        return raw.edge.probabilities(
            x, {n[len(k) + 1 :]: v for n, v in weights.items() if n.startswith(k + "_")}
        )

    return predict("match") * (0.72 + 0.28 * predict("full"))


@lru_cache(maxsize=1)
def _load(content, code, weights, parent):
    card = json.loads(content)
    if (card["version"], card["code"], card["weights"], card["parent"]) != (
        VERSION,
        code,
        weights,
        parent,
    ):
        raise ValueError("Registered surface-height detector differs")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return card, dict(f)


def registered():
    raw.previous.registered()
    return _load(
        CARD.read_bytes(),
        raw.edge.digest(__file__),
        raw.edge.digest(WEIGHTS),
        raw.edge.digest(raw.previous.CARD),
    )


def apply(graph, roof, g, opts, scores, selected):
    layer = raw.apply(graph, roof, g, opts, scores, selected)
    ids = {q["id"] for q in layer["missingValleyChanges"]}
    return {
        **layer,
        "version": VERSION,
        "checkpointSha256": raw.edge.digest(CARD),
        "lines": [{**q, "source": VERSION} if q["id"] in ids else q for q in layer["lines"]],
    }


def predict(graph, roof, g, height, origin, cell, earlier=()):
    """Origin is the aerial (x,y) of height[0,0]. Cells and heights are metres, rows run south."""
    cfg, weights = registered()
    opts, x = features(height, roof, g, origin, cell, graph, earlier)
    scores = probabilities(x, weights)
    return apply(
        graph, roof, g, opts, scores, raw.select(opts, scores, g, cfg["threshold"], cfg["limit"])
    )

"""Choose a complete continuous roof surface from the original photograph and optional registered heights."""

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely import affinity

from . import measured_valley_branches as measured
from . import roof_face_field as field_model
from . import roof_plane_envelope as geometry
from . import valley_branches as rank

VERSION = "roof-plane-network-v38"
CARD = measured.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


@dataclass
class Evidence:
    roof: object
    origin: np.ndarray
    g: float
    xy: np.ndarray
    z: np.ndarray
    normals: np.ndarray
    heat: np.ndarray
    neighbours: np.ndarray
    fitted: np.ndarray
    measured: bool
    cell: float


def evidence(field, roof, g, surface=None):
    origin = np.asarray(roof.centroid.coords[0])
    local = affinity.affine_transform(roof, [g, 0, 0, g, -origin[0] * g, -origin[1] * g])
    covered = False
    if surface is not None:
        bounds = (np.asarray(roof.bounds).reshape(2, 2) - surface[1]) * g / surface[2]
        covered = (bounds[0] >= -0.5).all() and (
            bounds[1] <= np.array(surface[0].shape[::-1]) - 0.5
        ).all()
    crop = (
        measured.roof_patch(surface[0], roof, g, np.asarray(surface[1]), surface[2])
        if covered
        else None
    )
    if crop is None:
        z = field.maps[2] * 4
        normals = field.maps[:2].transpose(1, 2, 0)
        mask, ref, cell = field.mask, field.origin, field.metres
        raw = []
        regions = field_model.dominant_slopes(
            field, dict(slopeBandwidth=0.13, smoothness=0.025, minAreaM2=2)
        )
        for k in np.unique(regions[mask]):
            use = (regions == k) & mask
            iy, ix = np.where(use)
            if len(ix) < 5:
                continue
            slope = np.median(normals[use], axis=0)
            intercept = np.median(z[use] - (np.c_[ix, iy] * cell) @ slope)
            raw.append((np.r_[slope, intercept], None, len(ix)))
    else:
        z, mask, ref = crop
        cell = surface[2]
        mask = mask.astype(bool)
        dy, dx = np.gradient(gaussian_filter(z, 0.4 / cell), cell)
        normals = np.stack([dx, dy], -1)
        raw = measured.planes(z, mask, cell)
    shift = (ref - origin) * g
    fitted = []
    for beta, _, _ in sorted(raw, key=lambda row: -row[2]):
        p = np.r_[beta[:2], beta[2] - shift @ beta[:2]]
        if all(np.linalg.norm(p[:2] - q[:2]) > 0.075 or abs(p[2] - q[2]) > 0.38 for q in fitted):
            fitted.append(p)
        if len(fitted) >= 9:
            break
    margin = distance_transform_edt(mask) * cell
    safe = mask & (margin > min(0.55, 0.2 * margin.max()))
    step = max(1, int(np.ceil(np.sqrt(safe.sum() / 1600))))
    subset = safe[::step, ::step]
    iy, ix = np.where(subset)
    if not len(ix):
        # Very small outlines can have no interior raster centre.
        return Evidence(
            local,
            origin,
            g,
            np.zeros((1, 2)),
            np.zeros(1),
            np.zeros((1, 2)),
            np.zeros((1, 3)),
            np.empty((0, 2), int),
            np.empty((0, 3)),
            False,
            cell,
        )
    indices = np.full(subset.shape, -1)
    indices[subset] = np.arange(len(ix))
    edges = []
    for left, right in ((indices[:, :-1], indices[:, 1:]), (indices[:-1, :], indices[1:, :])):
        valid = (left >= 0) & (right >= 0)
        edges.append(np.c_[left[valid], right[valid]])
    ix, iy = ix * step, iy * step
    xy = np.c_[ix, iy] * cell + shift
    z = z[iy, ix].copy()
    median = np.median(z)
    z -= median
    planes = np.asarray(fitted).reshape(-1, 3)
    planes[:, 2] -= median
    photo_xy = xy / g + origin
    heat = np.stack([field.at(k, photo_xy) for k in (3, 4, 5)], 1)
    return Evidence(
        local,
        origin,
        g,
        xy,
        z,
        np.clip(normals[iy, ix], -2, 2),
        heat,
        np.vstack(edges),
        planes,
        crop is not None,
        cell * step,
    )


def template_planes(e):
    yield "single", np.r_[np.median(e.normals, axis=0), 0.0][None, :], [(0,)]
    with np.errstate(invalid="ignore", divide="ignore"):
        corners = np.asarray(e.roof.minimum_rotated_rectangle.exterior.coords[:3])
    axes = np.diff(corners, axis=0)
    axes = axes / np.maximum(1e-9, np.linalg.norm(axes, axis=1)[:, None])
    boundary = np.array(e.roof.exterior.coords)
    projected = boundary @ axes.T
    lo, hi = projected.min(0), projected.max(0)

    def tent(low, high):
        return np.array(
            [
                np.r_[axis, -low[k]] if sign == 1 else np.r_[-axis, high[k]]
                for k, axis in enumerate(axes)
                for sign in (1, -1)
            ]
        )

    base = tent(lo, hi)
    for name, group in (("gable-x", (0, 1)), ("gable-y", (2, 3)), ("hipped", (0, 1, 2, 3))):
        yield name, base, [group]
    # A substantial re-entrant corner defines two intersecting wings. Check the
    # observed footprint in all quadrants before offering the joined surface.
    rect_area = max(1e-5, np.prod(hi - lo))
    if e.roof.area / rect_area > 0.94:
        return
    samples = e.xy @ axes.T
    for q in projected[:-1]:
        if np.min(np.minimum(q - lo, hi - q)) < 1.1:
            continue
        for keep_low in ((True, True), (True, False), (False, True), (False, False)):
            low, high = np.tile(lo, (2, 1)), np.tile(hi, (2, 1))
            for axis in (0, 1):
                (high if keep_low[axis] else low)[axis, axis] = q[axis]
            pairs = list(zip(low, high, strict=True))
            inside = [
                np.all((samples >= lower - 0.3) & (samples <= upper + 0.3), axis=1)
                for lower, upper in pairs
            ]
            expected = sum(np.prod(upper - lower) for lower, upper in pairs) - np.prod(
                np.minimum(high[0], high[1]) - np.maximum(low[0], low[1])
            )
            if (
                np.mean(inside[0] | inside[1]) < 0.93
                or abs(expected - e.roof.area) / rect_area > 0.12
            ):
                continue
            wings = np.vstack([tent(lower, upper) for lower, upper in pairs])
            yield "joined-gables", wings, [(0, 1), (6, 7)]
            yield "joined-hips", wings, [(0, 1, 2, 3), (4, 5, 6, 7)]
            return


def observations(e, planes, groups):
    values = e.xy @ planes[:, :2].T + planes[:, 2]
    ids = geometry.controlling(values, groups)
    z = values[np.arange(len(ids)), ids]
    return ids, z


def fit_template(e, planes, groups, name):
    ids, h = observations(e, planes, groups)
    center = np.median(h)
    slopes = planes[ids, :2]
    weight = 1 / (1 + abs(e.z - np.median(e.z)) * 0.10)
    if name == "single":
        scale = 1.0
    else:
        denom = (weight * (h - center) ** 2).sum() + (0.8 * (slopes**2).sum())
        scale = np.clip(
            ((weight * (h - center) * e.z).sum() + 0.8 * (slopes * e.normals).sum())
            / max(1e-6, denom),
            0.08,
            1.6,
        )
    p = planes * scale
    p[:, 2] += np.median(e.z - scale * h)
    return p


def fitted_wings(e):
    planes = e.fitted
    k = len(planes)
    if k < 2:
        return
    values = e.xy @ planes[:, :2].T + planes[:, 2]
    slope_error = np.linalg.norm(e.normals[:, None, :] - planes[None, :, :2], axis=2)
    dist = abs(values - e.z[:, None]) + 0.7 * slope_error
    region = dist.argmin(1)
    groups = {tuple(range(k))}
    groups.update(
        tuple(x)
        for x in combinations(range(k), 2)
        if np.dot(planes[x[0], :2], planes[x[1], :2]) < 0.06
    )
    for i in range(k):
        ix = np.where(region == i)[0]
        ix = ix[np.argsort(dist[ix, i], kind="stable")]
        for anchor in ix[: max(1, len(ix) // 2) : max(1, len(ix) // 18)]:
            # The local convex wing is the intersection of half-spaces above its observed face.
            groups.add(tuple(np.where(values[anchor] >= values[anchor, i] - 0.025)[0]))
    groups = sorted(groups)

    def cost(h, owner):
        return np.minimum(abs(h - e.z), 1.7) + 0.9 * np.minimum(
            slope_error[np.arange(len(h)), owner], 1.25
        )

    members = np.asarray([np.asarray(gr)[np.argmin(values[:, gr], axis=1)] for gr in groups])
    heights = values[np.arange(len(values))[None, :], members]
    errors = np.stack([cost(h, ix) for h, ix in zip(heights, members, strict=True)])
    # A good single tent can already overshoot a lower wing. Also grow from
    # the conservative lower bound, which can rise to each measured return.
    seeds = dict.fromkeys((int(np.argmin(errors.mean(1))), groups.index(tuple(range(k)))))
    for seed in seeds:
        choices = [seed]
        current, best = heights[seed].copy(), errors[seed].copy()
        for step_number in range(8):
            if step_number < 4 or step_number in (5, 7):
                yield "fitted", planes, [groups[j] for j in choices]
            higher = heights > current
            losses = np.where(higher, errors, best[None, :]).mean(1)
            take = int(np.argmin(losses))
            if losses[take] >= best.mean() - 0.002:
                break
            current = np.maximum(current, heights[take])
            best = np.where(higher[take], errors[take], best)
            choices.append(take)


def describe(e, planes, groups, family):
    ids, z = observations(e, planes, groups)
    slopes = planes[ids, :2]
    resid = abs(z - e.z)
    grad = np.linalg.norm(slopes - e.normals, axis=1)
    sizes = np.bincount(ids, minlength=len(planes)) / len(ids)
    a, b = e.neighbours.T
    a, b = a[ids[a] != ids[b]], b[ids[a] != ids[b]]
    boundary = np.empty((0, 2))
    kinds = np.empty(0, int)
    if len(a):
        delta = slopes[a] - slopes[b]
        normal = delta / np.maximum(1e-8, np.linalg.norm(delta, axis=1)[:, None])
        normal *= np.where(((e.xy[a] - e.xy[b]) * normal).sum(1) >= 0, 1, -1)[:, None]
        tangential = abs((slopes[a] * normal[:, ::-1] * [-1, 1]).sum(1))
        left, right = (slopes[a] * normal).sum(1), -(slopes[b] * normal).sum(1)
        kinds = np.where(
            np.minimum(left, right) > 0.035,
            2,
            np.where(np.maximum(left, right) < -0.035, (tangential > 0.10).astype(int), 3),
        )
        boundary = (e.xy[a] + e.xy[b]) / 2

    def distribution(values):
        return (
            [float(np.mean(values)), *np.quantile(values, [0.25, 0.5, 0.8, 0.95])]
            if len(values)
            else [0.0] * 5
        )

    f = [
        e.measured,
        len(groups),
        np.count_nonzero(sizes),
        np.log1p(e.roof.area),
        e.roof.area / max(1e-9, e.roof.convex_hull.area),
        *[
            family == k
            for k in (
                "single",
                "gable-x",
                "gable-y",
                "hipped",
                "joined-gables",
                "joined-hips",
                "fitted",
            )
        ],
        *distribution(resid),
        *distribution(grad),
        *distribution(np.linalg.norm(e.normals, axis=1)),
        *distribution(sizes[sizes > 0]),
        *distribution(np.abs(np.quantile(z, [0.1, 0.5, 0.9]) - np.quantile(e.z, [0.1, 0.5, 0.9]))),
    ]
    for k in range(4):
        use = kinds == k
        heat = (e.heat[a[use], min(k, 2)] + e.heat[b[use], min(k, 2)]) / 2
        f.extend([use.sum() * e.cell / max(1, np.sqrt(e.roof.area)), *distribution(heat)])
    return np.asarray(f, np.float32), ids, boundary, kinds


def candidates(e):
    seen = set()
    for family, planes, groups in list(template_planes(e)) + list(fitted_wings(e)):
        if family != "fitted":
            planes = fit_template(e, planes, groups, family)
        planes, remap = np.unique(np.round(planes, 8), axis=0, return_inverse=True)
        groups = [tuple(np.unique(remap[list(group)])) for group in groups]
        x, ids, points, kinds = describe(e, planes, groups, family)
        _, inverse = np.unique(ids, return_inverse=True)
        # Renumber in spatial order, so equivalent partitions do not bias learning.
        _, first = np.unique(inverse, return_index=True)
        canonical = (first[inverse].tobytes(), kinds.tobytes())
        if canonical in seen:
            continue
        seen.add(canonical)
        yield family, planes, groups, x, ids, points, kinds


def layout_features(x):
    # Compare fit residuals, pitch and fold evidence with the alternatives for
    # this same footprint. Neither the address nor the survey enters this vector.
    relative = x[:, 12:]
    return np.column_stack(
        (x, relative - np.mean(relative, axis=0), relative - np.min(relative, axis=0))
    ).astype(np.float32)


def identity():
    return dict(
        network=measured.raw.edge.digest(__file__),
        geometry=measured.raw.edge.digest(geometry.__file__),
        surface=measured.raw.edge.digest(measured.__file__),
        field=measured.raw.edge.digest(field_model.__file__),
        aerialWeights=measured.raw.edge.digest(field_model.WEIGHTS),
        weights=measured.raw.edge.digest(WEIGHTS),
    )


@lru_cache(maxsize=2)
def _registered(raw, hashes):
    spec = json.loads(raw)
    if spec["version"] != VERSION or spec["sha256"] != dict(hashes):
        raise ValueError("Whole-roof model differs from its registration")
    with np.load(WEIGHTS, allow_pickle=False) as data:
        return spec, dict(data)


def registered():
    return _registered(CARD.read_bytes(), tuple(identity().items()))


def predict(photo, roof, g, surface=None, field=None):
    spec, weights = registered()
    field = field if field is not None else field_model.infer(photo, roof, g)
    e = evidence(field, roof, g, surface)
    options = list(candidates(e))
    scores = rank.tree_scores(layout_features(np.stack([row[3] for row in options])), weights)
    i = int(np.argmax(scores))
    name, p, groups, *_ = options[i]
    result = geometry.drawing(e.roof, p, groups, e.origin, g)
    for item in result["lines"] + result["apexes"] + result["visibleSeams"]:
        item["score"] = round(float(np.clip(scores[i], 0, 1)), 4)
    return dict(
        **result,
        version=VERSION,
        status="whole-roof geometry trial",
        checkpointSha256=spec["sha256"]["weights"],
        layout=name,
        source="registered heights and aerial" if e.measured else "aerial",
        layoutScore=float(scores[i]),
        faceAudit=dict(
            openFolds=0, uncertainBoundaries=len(result["visibleSeams"]), status="candidate"
        ),
    )

"""Fit pitched roof families as connected planes clipped to the actual building footprint."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Polygon

from . import roof_hipped_surface as hipped
from . import roof_shape_observations as observed
from .measured_valley_branches import sample
from .roof_fold_evidence import KINDS, evaluate_head
from .roof_segment_model import face_data, pieces, polygons

FAMILIES = (
    "gable",
    "one-hip",
    "two-hip",
    "pyramid",
    "winged",
    "single-plane",
    "image-crest",
    "laser-pitches",
    "laser-wings",
    "new-ridge",
    "new-hip",
    "new-valley",
)
CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)


@dataclass
class Frame:
    origin: np.ndarray
    axes: np.ndarray

    def world(self, points):
        return self.origin + np.asarray(points) @ self.axes


def proposals(span, width):
    depth = np.unique(np.minimum(0.46, np.array([0.25, 0.46, 0.68]) * width / span))
    tips = np.r_[0.0, depth]
    rows = []
    for mid, lean, a, b in product(np.linspace(0.28, 0.72, 9), (-0.07, 0.0, 0.07), tips, tips):
        if a + b <= 0.90:
            rows.append((mid, lean, a, b, int(a > 0) + int(b > 0)))
    if max(span, width) / min(span, width) < 1.65:
        rows.extend((mid, 0.0, s, 1 - s, 3) for mid, s in product((0.42, 0.5, 0.58), repeat=2))
    return np.asarray(rows)


def slope_fit(phi, z):
    h = phi - phi.mean(axis=1, keepdims=True)
    zz = z - np.median(z)
    lo, hi = np.quantile(zz, [0.035, 0.965])
    zz = np.clip(zz, lo, hi)
    zz -= zz.mean()
    cov = (h * zz).mean(axis=1)
    gradient = np.maximum(0, cov / np.maximum((h * h).mean(axis=1), 1e-8))
    residual = np.abs(zz - gradient[:, None] * h)
    return np.clip(1 - residual.mean(axis=1) / max(np.mean(abs(zz)), 0.12), -1, 1), gradient


def family_fits(obs, frame, span, width):
    a = np.linspace(0.045, 0.955, 21)
    xy = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
    world = frame.world(xy)
    valid = shapely.contains_xy(obs.roof, world[:, 0], world[:, 1])
    if valid.sum() < 60:
        return []
    s, t = xy[valid].T
    pixels = world[valid] - obs.profile.origin
    photo = sample(gaussian_filter(obs.gray, max(0.8, 0.22 / obs.g)), pixels)
    photo = np.clip(photo, *np.quantile(photo, [0.04, 0.96]))
    scatter = max(photo.var(), 0.0004)
    params = proposals(span, width)
    mid, tilt, da, db, family = params.T
    center = mid[:, None] + tilt[:, None] * (s - 0.5)
    pot = np.stack(
        (
            t / center,
            (1 - t) / (1 - center),
            s / np.maximum(da[:, None], 1e-6),
            (1 - s) / np.maximum(db[:, None], 1e-6),
        )
    )
    phi = pot.min(axis=0)
    plane = pot.argmin(axis=0)
    variance = np.zeros(len(params))
    for j in range(4):
        group = plane == j
        n = group.sum(axis=1)
        contrast = (group * (photo - photo.mean())).sum(axis=1)
        variance += contrast**2 / np.maximum(1, n)
    explained = variance / (len(photo) * scatter)
    # A long, coherent physical crease should also be visible on the near-axis
    # pixels. This resolves axis offsets that fall between the grid stations.
    optical = np.zeros(len(params))
    along = np.linspace(0.075, 0.925, 15)[None, :]
    x = da[:, None] + (1 - da - db)[:, None] * along
    y = mid[:, None] + tilt[:, None] * (x - 0.5)
    axis = frame.world(np.stack((x, y), axis=-1)) - obs.profile.origin
    norm = frame.axes[1] / np.linalg.norm(frame.axes[1])
    left, center_rgb, right = (
        sample(obs.gray, axis + norm * d / obs.g) for d in (-0.32, 0.0, 0.32)
    )
    optical[:] = (
        np.minimum(abs(left - right), 0.26) + np.minimum(abs(left + right - 2 * center_rgb), 0.22)
    ).mean(axis=1)
    optical[family == 3] = 0
    fit = np.zeros(len(params))
    rise = np.zeros(len(params))
    if obs.profile.height is not None:
        loc = (world[valid] - obs.profile.ref) * obs.g / obs.profile.cell
        fit, rise = slope_fit(phi, sample(obs.profile.height, loc))
    score = 0.72 * explained + 1.05 * optical - 0.04 * abs(mid - 0.5) - 0.03 * abs(tilt)
    if obs.profile.height is not None:
        score = 0.84 * fit + 0.16 * score
    out = []
    for fam in np.unique(family):
        ids = np.flatnonzero(family == fam)
        i = ids[np.argmax(score[ids])]
        out.append((int(fam), params[i, :4], [explained[i], optical[i], fit[i], rise[i], score[i]]))
    return out


def draw(roof, g, frame, params, family):
    mid, lean, a, b = params
    left = np.array([a, mid + lean * (a - 0.5)])
    right = np.array([1 - b, mid + lean * (0.5 - b)])
    if family == 3:
        right = left
    p, q = frame.world([left, right])
    c0, c1, c2, c3 = frame.world(CORNERS)
    cells = [[c0, c1, q, p], [c2, c3, p, q]]
    edges = [] if family == 3 else [(p, q, "ridge", 0, 1)]
    for extent, tip, c, d in ((a, p, c0, c3), (b, q, c1, c2)):
        if extent:
            end = len(cells)
            cells.append([c, d, tip])
            edges.extend(((c, tip, "hip", 0, end), (d, tip, "hip", 1, end)))
    faces, owners = [], []
    for vertices in cells:
        parts = list(polygons(roof.intersection(Polygon(vertices))))
        idx = []
        for part in parts:
            if part.area * g * g < 0.004:
                continue
            idx.append(len(faces))
            faces.append(part)
        if not idx:
            return None
        owners.append(idx)
    union = shapely.union_all(faces)
    if (
        roof.symmetric_difference(union).area + abs(sum(f.area for f in faces) - union.area)
    ) * g * g > 0.004:
        return None
    borders = [f.boundary.buffer(0.006 / g) for f in faces]
    lines = []
    for u, v, kind, i, j in edges:
        for path in pieces(roof.intersection(LineString([u, v]))):
            if path.length * g < 0.25:
                continue
            linked = [
                k
                for group in (i, j)
                for k in owners[group]
                if path.intersection(borders[k]).length >= 0.995 * path.length
            ]
            if len(linked) != 2:
                return None
            points = np.asarray([path.coords[0], path.coords[-1]]).round(6).tolist()
            lines.append(
                dict(
                    id=f"shape-fold-{len(lines) + 1}",
                    kind=kind,
                    points=points,
                    faces=[f"face-{k + 1}" for k in linked],
                    source="fitted roof planes",
                )
            )
    if not lines or len(faces) > 8:
        return None

    def node(point):
        return tuple(np.round(point, 5))

    peaks = {node(pt) for line in lines if line["kind"] == "ridge" for pt in line["points"]}
    if family == 3 and all(
        min(np.linalg.norm(np.asarray(line["points"]) - p, axis=1)) * g < 0.01 for line in lines
    ):
        peaks.add(node(p))
    return dict(
        lines=lines,
        roofFaces=[face_data(f, i, g) for i, f in enumerate(faces)],
        apexes=[
            dict(id=f"shape-apex-{i + 1}", point=list(pt), score=1.0)
            for i, pt in enumerate(sorted(peaks))
        ],
    )


def available(base):
    count = len(base["lines"])
    return count < 8 or (count <= 12 and len({q["kind"] for q in base["lines"]}) <= 1)


def graph_features(obs, graph, fold):
    ls = graph["lines"]
    out = [len(graph["roofFaces"]), len(graph["apexes"]), len(ls)]
    if ls:
        paths = np.asarray([q["points"] for q in ls])
        scores = evaluate_head(obs.matrix(paths), fold)
        lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * obs.g
    for k, cat in enumerate(KINDS):
        ids = [j for j, q in enumerate(ls) if q["kind"] == cat]
        if not ids:
            out.extend([0.0] * 5)
            continue
        length, role = lengths[ids], scores[ids, k]
        out.extend(
            [
                len(ids),
                length.sum(),
                role.min(),
                np.average(role, weights=length),
                np.average(scores[ids, 3], weights=length),
            ]
        )
    return np.asarray(out)


def plane_evidence(obs, frame):
    axis = np.linspace(0.06, 0.94, 21)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    world = frame.world(xy)
    inside = shapely.contains_xy(obs.roof, world[:, 0], world[:, 1])
    xy, world = xy[inside], world[inside]
    if len(xy) < 24:
        return np.zeros(8)
    design = np.column_stack([np.ones(len(xy)), xy - 0.5])

    def residual(values):
        v = np.clip(values, *np.quantile(values, [0.03, 0.97]))
        coef = np.linalg.lstsq(design, v, rcond=None)[0]
        err = abs(v - design @ coef)
        return [v.std(), np.median(err), np.quantile(err, 0.8), np.linalg.norm(coef[1:])]

    rgb = residual(sample(obs.gray, world - obs.profile.origin))
    laser = (
        [0.0] * 4
        if obs.profile.height is None
        else residual(
            sample(obs.profile.height, (world - obs.profile.ref) * obs.g / obs.profile.cell)
        )
    )
    return np.r_[rgb, laser]


def alternatives(obs, base, fold, image, surface=None):
    roof, g = obs.roof, obs.g
    if not available(base) or not roof.is_valid or not 16 < roof.area * g * g < 1300:
        return []
    rect = np.asarray(roof.minimum_rotated_rectangle.exterior.coords[:4])
    v = rect[[1, 3]] - rect[0]
    dimensions = np.linalg.norm(v, axis=1) * g
    if dimensions.min() < 2.4:
        return []
    fill = min(1, roof.area * g * g / np.prod(dimensions))
    simple = roof.simplify(0.22 / g, preserve_topology=True)
    n = len(simple.exterior.coords) - 1
    planar = plane_evidence(obs, Frame(rect[0], v))
    context = [fill, dimensions.min(), dimensions.max(), n, len(roof.interiors), *planar]
    original = graph_features(obs, base, fold)
    options = []

    def offer(fam, graph, evidence):
        if graph is None:
            return
        proposed = graph_features(obs, graph, fold)
        x = np.r_[
            np.eye(len(FAMILIES))[fam], context, evidence, proposed, original, proposed - original
        ]
        options.append((FAMILIES[fam], graph, x))

    if fill > 0.61 and not roof.interiors:
        for axes in (v, v[::-1]):
            span, width = np.linalg.norm(axes, axis=1) * g
            if span / width < 0.58:
                continue
            frame = Frame(rect[0], axes)
            for fam, params, evidence in family_fits(obs, frame, span, width):
                if fam and fill < 0.79:
                    continue
                gr = draw(roof, g, frame, params, fam)
                offer(fam, gr, [*evidence, *params, span / width])
            for mid, tilt, length, ridge, aligned, gain in observed.crests(obs, frame, fold):
                params = (mid, tilt, 0.0, 0.0)
                graph = draw(roof, g, frame, params, 0)
                offer(6, graph, [length, ridge, aligned, 0, gain, *params, span / width])
    if 6 <= n <= 16 and fill < 0.985:
        layout = hipped.hypothesis(roof, g)
        if layout is not None and "valley" in layout.kinds:
            # Both incident faces share each skeleton vertex, including concave outlets.
            observation = hipped.Observation(image, roof, g, surface)
            xy = observation.fit(layout)
            gr = layout.drawing(xy, g)
            if gr is not None:
                fs = [Polygon(f["ring"], f["holes"]) for f in gr["roofFaces"]]
                union = shapely.union_all(fs)
                if (
                    union.symmetric_difference(roof).area
                    + abs(sum(f.area for f in fs) - union.area)
                ) * g * g < 0.004:
                    peaks = {
                        tuple(p)
                        for line in gr["lines"]
                        if line["kind"] == "ridge"
                        for p in line["points"]
                    }
                    gr["apexes"] = [
                        dict(id=f"shape-apex-{i + 1}", point=list(pt), score=1.0)
                        for i, pt in enumerate(sorted(peaks))
                    ]
                    slope = observation.slope_agreement(gr, layout) or 0
                    offer(
                        4,
                        gr,
                        [0, 0, slope, 0, slope, 0, 0, 0, 0, max(dimensions) / min(dimensions)],
                    )
    for name, graph, features in observed.measured(obs):
        offer(FAMILIES.index(name), graph, features)
    # A missing fold can have strong support even when the other folds of the
    # proposed footprint shape do not. Only retain a partial layout when its
    # boundaries also support every existing stroke with the same role and span.
    if len(base["lines"]) <= 5:
        distinct = set()
        for name, shape, original_x in list(options):
            if len(shape["lines"]) < 2:
                continue
            paths = np.asarray([q["points"] for q in shape["lines"]])
            kinds = np.asarray([q["kind"] for q in shape["lines"]])
            occupied = set()
            for old in base["lines"]:
                old_xy = np.asarray(old["points"])
                dist = (
                    np.minimum(
                        np.linalg.norm(paths - old_xy, axis=-1).max(1),
                        np.linalg.norm(paths - old_xy[::-1], axis=-1).max(1),
                    )
                    * g
                )
                nearest = int(np.argmin(np.where(kinds == old["kind"], dist, np.inf)))
                if kinds[nearest] != old["kind"] or dist[nearest] > 0.42 or nearest in occupied:
                    break
                occupied.add(nearest)
            else:
                strength = evaluate_head(obs.matrix(paths), fold)
                for k, role in enumerate(KINDS):
                    eligible = [i for i in np.flatnonzero(kinds == role) if i not in occupied]
                    if not eligible:
                        continue
                    best = max(eligible, key=lambda i: strength[i, k])
                    ends = paths[best]
                    key = (role, tuple(sorted(tuple(x) for x in np.round(ends * g, 1))))
                    if key in distinct:
                        continue
                    distinct.add(key)
                    active = occupied | {best}
                    lines = [q for i, q in enumerate(shape["lines"]) if i in active]
                    tips = {
                        tuple(np.round(p, 4))
                        for q in lines
                        if q["kind"] == "ridge"
                        for p in q["points"]
                    }
                    peaks = [a for a in shape["apexes"] if tuple(np.round(a["point"], 4)) in tips]
                    hidden = [q for i, q in enumerate(shape["lines"]) if i not in active]
                    graph = {**shape, "lines": lines, "apexes": peaks, "visibleSeams": hidden}
                    length = np.linalg.norm(ends[1] - ends[0]) * g
                    info = [
                        strength[best, k],
                        strength[best, 3],
                        length,
                        len(paths),
                        len(occupied),
                        original_x[len(FAMILIES) + len(context)],
                        float(name == "laser-pitches"),
                        float(name == "laser-wings"),
                        float(name == "winged"),
                        k,
                    ]
                    offer(9 + k, graph, info)
    if base["lines"]:
        single = dict(lines=[], roofFaces=[face_data(roof, 0, g)], apexes=[])
        offer(5, single, [0] * 10)
    return options

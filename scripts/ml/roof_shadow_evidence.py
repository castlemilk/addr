"""Native image evidence and connected intersections of eave planes.

Geometry is computed in metres. Only sampling crosses into the photo frame.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from . import roof_plane_intersections as planes
from .intersecting_pitch_evidence import cross, units

norm = np.linalg.norm


@dataclass
class Plan:
    points: np.ndarray
    n: int
    edges: list
    times: np.ndarray
    links: list


def adjacency(size, edges):
    links = [[] for _ in range(size)]
    for i, j in edges:
        links[i].append(j)
        links[j].append(i)
    return links


def on_plane(a, b, c, d):
    """Intersection of a crest with the axis of an adjacent wing."""
    u = units(b - a)
    v = units(d - c)
    if abs(cross(u, v)) < 0.72:
        return
    return a + u * cross(c - a, v) / cross(u, v)


def solve(roof, g):
    from py_straight_skeleton import compute_skeleton

    if not roof.is_valid or any(Polygon(h).area * g * g > 0.025 for h in roof.interiors):
        return
    poly = orient(scale(Polygon(roof.exterior), xfact=g, yfact=g, origin=(0, 0)), sign=1.0)
    ring = np.asarray(poly.exterior.coords[:-1])
    n = len(ring)
    if not 5 <= n <= 30:
        return
    v = np.roll(ring, -1, axis=0) - ring
    if norm(v, axis=1).min() < 0.16:
        return
    corner = cross(np.roll(units(v), 1, axis=0), units(v))
    if not (corner < -0.38).any():
        return
    try:
        sk = compute_skeleton(exterior=ring.tolist(), holes=[])
        pts = np.array([[p.position.x, p.position.y] for p in sk.nodes])
        time = np.array([p.time for p in sk.nodes])
        ids = {id(v): k for k, v in enumerate(sk.nodes)}
        edges = [(ids[id(a)], ids[id(b)]) for a, b in sk.arc_iterator()]
    except (ArithmeticError, ValueError, RuntimeError, IndexError, AssertionError):
        return
    if not len(edges) or not np.allclose(pts[:n], ring) or not np.isfinite(pts).all():
        return
    # Collapse numerical slivers. Never remove genuine short eave returns.
    for a, b in list(edges):
        if a < n or b < n or norm(pts[a] - pts[b]) > 0.105:
            continue
        pts[a] = (pts[a] + pts[b]) / 2
        edges = [(a if i == b else i, a if j == b else j) for i, j in edges if {i, j} != {a, b}]
    links = adjacency(len(pts), edges)
    # At a run-through valley the adjacent crest can meet its side before
    # the numerical stop. The remaining span belongs to the next plane.
    for a in np.where(corner < -0.38)[0]:
        if len(links[a]) != 1:
            continue
        b = links[a][0]
        if b < n:
            continue
        for t in links[b]:
            if t < n or norm(pts[t] - pts[b]) < 0.6 or norm(pts[t] - pts[a]) < 0.9:
                continue
            if LineString(pts[[a, b]]).distance(Point(pts[t])) > 0.18:
                continue
            edges = [(i, j) for i, j in edges if {i, j} != {a, b}] + [(int(a), t)]
            break
    links = adjacency(len(pts), edges)
    crest_pairs = set()
    # Opposing hips can leave a tiny diagonal between two perpendicular
    # ridge axes on slightly different pitches. Fit one connected junction.
    for a in np.where(corner < -0.38)[0]:
        if len(links[a]) != 1:
            continue
        b = links[a][0]
        if b < n or len(links[b]) != 3:
            continue
        for c in links[b]:
            if c < n or len(links[c]) != 3 or norm(pts[b] - pts[c]) > 0.88:
                continue
            arm = next(t for t in links[b] if t not in (a, c))
            if arm < n or abs(time[arm] - time[b]) > 0.09 or norm(pts[arm] - pts[b]) < 0.75:
                continue
            opposite = [
                t
                for t in links[c]
                if t != b
                and t >= n
                and abs(time[t] - time[c]) < 0.09
                and norm(pts[t] - pts[c]) > 1.8
            ]
            if len(opposite) != 1:
                continue
            other = opposite[0]
            point = on_plane(pts[arm], pts[b], pts[other], pts[c])
            if point is None or max(norm(point - pts[b]), norm(point - pts[c])) > 1.1:
                continue
            if not poly.contains(Point(point)):
                continue
            if any(
                norm(pts[k] - point) < 0.60
                or units(pts[k] - point) @ units(pts[k] - pts[near]) < 0.952
                for near in (b, c)
                for k in links[near]
                if k not in (b, c)
            ):
                continue
            pts[c] = point
            crest_pairs.add(frozenset((int(c), int(arm))))
            edges = [(c if i == b else i, c if j == b else j) for i, j in edges if {i, j} != {b, c}]
            links = adjacency(len(pts), edges)
            break
    if len(set(tuple(sorted(q)) for q in edges)) != len(edges):
        return
    labelled = []
    for i, j in edges:
        if j < n:
            i, j = j, i
        if i == j or j < n:
            return
        if i < n:
            kind = "valley" if corner[i] < -0.38 else "hip" if corner[i] > 0.38 else "unclassified"
        else:
            kind = (
                "ridge"
                if frozenset((i, j)) in crest_pairs or abs(time[i] - time[j]) < 0.12
                else "hip"
            )
        labelled.append((int(i), int(j), kind))
    return Plan(pts, n, labelled, time, links)


def enhanced(rgb):
    # Deskew locally in the sampler. Contrast-limited equalisation and
    # adaptive background removal retain small steps across a shadow.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eq = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(6, 6)).apply(gray)
    delta = eq.astype("f4") - cv2.GaussianBlur(eq.astype("f4"), (0, 0), 3.4)
    energy = cv2.GaussianBlur(abs(delta), (0, 0), 2.5)
    return np.stack(
        [gray.astype("f4"), eq.astype("f4"), np.clip(delta / (energy + 6), -2, 2) * 36 + 110],
        axis=2,
    )


def read_at(image, sites):
    shape = sites.shape[:-1]
    return (
        cv2.remap(
            image,
            sites.reshape(shape[0], -1, 2).astype("f4"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(*shape, 3)
        .astype("f4")
    )


def strips(rgb, high, paths, g, offset):
    start, end = paths.transpose(1, 0, 2)
    along = units(end - start)
    sides = along[:, ::-1] * [-1, 1]
    t = np.linspace(0.075, 0.925, 25)
    profile = np.array([-0.60, -0.36, -0.20, -0.105, 0, 0.105, 0.2, 0.36, 0.60])
    sites = (
        start[:, None, None]
        + (end - start)[:, None, None] * t[None, :, None, None]
        + sides[:, None, None] * profile[None, None, :, None]
    ) / g + offset
    raw = read_at(rgb, sites)
    aug = read_at(high, sites)
    features = []
    for a in (raw, aug):
        left, right = a[:, :, 2], a[:, :, 6]
        diff = right - left
        slim = a[:, :, 5] - a[:, :, 3]
        far = a[:, :, 7] - a[:, :, 1]
        cap = a[:, :, 4] - (a[:, :, 3] + a[:, :, 5]) / 2
        err = abs(left - a[:, :, 0]) + abs(right - a[:, :, 8])
        features.extend(
            [
                abs(diff.mean(1)),
                abs(diff).mean(1),
                abs(slim.mean(1)),
                abs(far.mean(1)),
                abs(cap.mean(1)),
                abs(cap).mean(1),
                err.mean(1),
                np.mean(diff * far > 0, axis=1),
                np.minimum(abs(diff[:, :12].mean(1)), abs(diff[:, 12:].mean(1))),
                np.std(diff, axis=1),
                abs(diff.mean(1)) / (abs(diff).mean(1) + 4),
            ]
        )
    return np.column_stack(features)


def bank(photo, roof, g, offset):
    plan = solve(roof, g)
    if not plan:
        return
    xyz = plan.points
    valves = [
        i
        for i, (a, b, k) in enumerate(plan.edges)
        if k == "valley" and norm(xyz[b] - xyz[a]) > 1.15
    ]
    if not valves:
        return
    rgb = np.asarray(photo.convert("RGB"))
    high = enhanced(rgb)
    paths = np.array([xyz[[a, b]] for a, b, k in plan.edges])
    x = strips(rgb, high, paths, g, offset)
    size = norm(paths[:, 1] - paths[:, 0], axis=1)
    axis = planes.frame(roof)
    ring = xyz[: plan.n]
    edge = units(np.roll(ring, -1, axis=0) - ring)
    rows = []
    for i in valves:
        a, b, _ = plan.edges[i]
        p = paths[i]
        widths = norm(ring[[(a - 1) % plan.n, (a + 1) % plan.n]] - p[0], axis=1)
        ray = units(p[1] - p[0])
        bis = units(edge[a] - edge[a - 1])
        links = [j for j, (u, v, k) in enumerate(plan.edges) if j != i and (b == u or b == v)]
        if not links:
            return
        rad = units(np.asarray([xyz[t] for t in plan.links[b] if t != a]) - p[1])
        angle = rad @ ray
        ridge = [j for j in links if plan.edges[j][2] == "ridge"]
        # A valley is judged with the other two or more arms of the node.
        geo = [
            size[i],
            min(widths),
            max(widths),
            plan.times[b],
            plan.times[b] / size[i],
            ray @ bis,
            abs(edge[a] @ edge[a - 1]),
            abs(axis @ ray).max(),
            len(links),
            len(ridge),
            size[links].min(),
            size[links].max(),
            size[ridge].max(initial=0),
            angle.min(),
            angle.max(),
            abs(angle).max(),
            abs(angle).min(),
            len(valves),
        ]
        nearby = x[links][:, [0, 4, 12, 18, 24, 30, 33, 37, 45, 49, 53, 57]]
        rows.append(np.concatenate([geo, x[i], nearby.min(0), nearby.max(0), nearby.mean(0)]))
    return plan, valves, paths[valves], np.asarray(rows, dtype="f4")


def shadow_return(photo, roof, g, offset):
    """Check a stepped eave for a bright rail beyond a dark, empty rectangle.

    In a deskewed local frame, three parallel runs must bracket a return.
    Require two tile continuations, a dark band, a coherent perpendicular
    colour edge and a separate bright rim. Darkness on its own is ambiguous.
    """
    if roof.interiors or not roof.is_valid:
        return
    ring = np.asarray(roof.exterior.coords[:-1])
    if not 8 <= len(ring) <= 36:
        return
    rgb = np.asarray(photo.convert("RGB"))
    high = None
    for direction in (ring, ring[::-1]):
        for i in range(len(direction)):
            r = np.roll(direction, -i, axis=0)
            a, o, b, c, d, e = r[:6]
            u = units(c - b)
            v = u[::-1] * [-1, 1]
            if (b - o) @ v < 0:
                v = -v
            width = (c - b) @ u
            depth = (b - o) @ v
            height = (d - o) @ v
            if not (
                2.4 <= width * g <= 9.5
                and 1.0 <= height * g <= 4.0
                and 0.55 <= (depth - height) * g <= 2.4
                and (e - d) @ u * g > 1.6
                and (o - a) @ u * g > 0.45
            ):
                continue
            if (
                max(abs((b - o) @ u), abs((d - c) @ u), abs((e - d) @ v), abs((a - o) @ v)) * g
                > 0.12
            ):
                continue

            def sample(xs, ys, img=rgb, o=o, u=u, v=v):
                sites = (
                    o
                    + offset
                    + np.asarray(xs)[None, :, None] * u
                    + np.asarray(ys)[:, None, None] * v
                )
                if np.any(sites < 1) or np.any(sites > np.array(img.shape[1::-1]) - 2):
                    return
                return read_at(img, sites)

            xs = np.linspace(0, width, round(width * g / 0.045) + 1)
            ys = np.linspace(height * 0.33, height * 0.84, 9)
            strip = sample(xs, ys)
            if strip is None:
                continue
            luma = strip @ np.array([0.299, 0.587, 0.114])
            levels = np.median(luma, axis=0)
            dark = np.median(levels[(xs > 0.38 / g) & (xs < width * 0.44)])
            light = np.median(levels[xs > width - 0.65 / g])
            if not (dark < 58 and light - dark > 54 and light > 2.1 * dark):
                continue
            if high is None:
                high = enhanced(rgb)
            detail = sample(xs, ys, high)
            step = max(1, round(0.20 / g / xs[1]))
            change = np.diff(np.median(detail[:, :, :2], axis=0), axis=0).mean(1)
            score = np.convolve(change, np.ones(step * 2), "same")
            search = (xs[:-1] >= max(width * 0.39, 1.4 / g)) & (xs[:-1] <= width - 0.7 / g)
            ix = int(np.argmax(np.where(search, score, -np.inf)))
            # A broad response peaks anywhere on a plateau. Centre the
            # positive gradient within that peak, between pixel centres.
            centres = (xs[:-1] + xs[1:]) * 0.5
            mass = np.maximum(0.0, change) * (abs(centres - xs[ix]) <= 0.23 / g)
            if mass.sum() < 36:
                continue
            x = float(centres @ mass / mass.sum())
            if not (max(width * 0.39, 1.4 / g) <= x <= width - 0.7 / g):
                continue
            left = (xs > 0.4 / g) & (xs < x - 0.3 / g)
            right = xs > x + 0.26 / g
            if (luma[:, left] < dark + 29).mean() < 0.79 or (
                luma[:, right] > dark + 42
            ).mean() < 0.83:
                continue
            rising = (np.median(luma[:, right], axis=1) - np.median(luma[:, left], axis=1)) > 50
            if rising.mean() < 0.86:
                continue
            above = sample(xs[left], np.linspace(-0.68, -0.24, 7) / g)
            below = sample(xs, np.linspace(height + 0.22 / g, depth - 0.25 / g, 5))
            rail = sample(xs, np.linspace(depth - 0.12 / g, depth + 0.18 / g, 6))
            if any(z is None for z in (above, below, rail)):
                continue
            if (below.mean(2) < dark + 28).mean() < 0.77 or np.median(rail) < dark + 51:
                continue
            face = np.median(above, axis=(0, 1))
            other = np.median(strip[:, right], axis=(0, 1))
            if face.mean() < dark + 55 or norm(face / face.mean() - other / other.mean()) > 0.215:
                continue
            if (strip[:, :, 1] - strip[:, :, [0, 2]].mean(2) > 12).mean() > 0.1:
                continue
            first = o + x * u
            end = first + height * v
            trial = Polygon(np.vstack([a, first, end, r[5:]]))
            if (
                not trial.is_valid
                or trial.difference(roof).area * g * g > 0.04
                or not 0.88 < trial.area / roof.area < 0.995
            ):
                continue
            return orient(trial, sign=1.0 if roof.exterior.is_ccw else -1.0), dict(
                removedM2=round((roof.area - trial.area) * g * g, 3),
                corners=[first.tolist(), end.tolist()],
                previous=[o.tolist(), b.tolist()],
                insetM=round(float(x * g), 3),
                dark=round(float(dark), 1),
                surface=round(float(light), 1),
                rail=round(float(np.median(rail)), 1),
                consistentRows=int(rising.sum()),
                rows=len(ys),
            )

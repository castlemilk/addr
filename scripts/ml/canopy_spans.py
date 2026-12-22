"""Generate short, outward eave repairs. Native pixels in, native pixels out.

Never infer a roof from a convex hull. Retain distinct hypotheses for the
continuation of the exposed end, a square corner and the meeting of two rays.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon, get_parts

from .roof_corner_anchors import spans


def cross(u, v):
    return float(u[0] * v[1] - u[1] * v[0])


def unit(phi):
    return np.array([np.cos(phi), np.sin(phi)])


def direction(vec):
    return float(np.arctan2(vec[1], vec[0]))


def axes(v):
    d = np.diff(np.vstack([v, v[0]]), axis=0)
    lengths = np.linalg.norm(d, axis=1)
    return np.angle(np.sum(lengths**1.5 * np.exp(4j * np.arctan2(d[:, 1], d[:, 0])))) / 4


def turn(axis, delta):
    return axis + np.pi * 0.5 * round((delta - axis) * 2 / np.pi)


@dataclass
class Span:
    shape: Polygon
    added: object
    old: np.ndarray
    new: np.ndarray
    family: str
    geometry: dict


def alternatives(v, g, axis):
    a, b = v[0], v[-1]
    u, w = v[1] - a, b - v[-2]
    x, y = np.linalg.norm(u), np.linalg.norm(w)
    if min(x, y) * g < 0.24:
        return
    u = u / x
    w = w / y
    s = cross(u, w)
    if s > 0.72:
        i, j = cross(b - a, w) / s, cross(u, b - a) / s
        if (i - x) * g > -0.08 and (j - y) * g > -0.08:
            yield "rays", a + i * u
    # Bearings from both ends may be truncated by a tree. Resolve the
    # local roof axis with the support from the rest of the same polygon.
    base = direction(b - a)
    ang = turn(axis, base - 0.25 * np.pi)
    if abs(base - ang) > np.pi / 2 + 0.05:
        ang += np.pi / 2
    for kind, t in [("opposite", unit(ang)), ("leading", u), ("trailing", np.array([w[1], -w[0]]))]:
        length = t @ (b - a)
        depth = cross(t, b - a)
        if min(length, depth) * g < 0.57 or max(length, depth) * g > 22:
            continue
        if not (t @ u > 0.58 or cross(t, w) > 0.58):
            continue
        if kind != "opposite" and abs(np.sin(2 * (direction(t) - axis))) > 0.54:
            continue
        yield kind, a + t * length
    # With several parallel retreats, the intermediate exposed lip
    # bounds a shallower continuation than the outermost short cap.
    if len(v) >= 6 and u @ w > 0.945 and x * g > 0.8 and y * g > 0.8:
        for chain, flip in ((v, False), (v[::-1], True)):
            e = chain[1] - chain[0]
            e = e / np.linalg.norm(e)
            normal = np.array([e[1], -e[0]]) * (-1 if flip else 1)
            outer = (chain[-1] - chain[0]) @ normal
            if outer * g < 0.5:
                continue
            for aa, bb in zip(chain[2:-2], chain[3:-1], strict=True):
                s = bb - aa
                if np.linalg.norm(s) * g < 1 or s @ e < 0.95 * np.linalg.norm(s):
                    continue
                height = (aa - chain[0]) @ normal
                if 0.17 * outer < height < 0.85 * outer:
                    yield "lip", chain[0] + height * normal
    if abs(np.sin(2 * (base - axis))) < 0.38:
        yield "straight", None


def generate(p, g):
    v, t, _, d = spans(p)
    bearing = axes(v)
    n = len(v)
    points = np.vstack((v, v))
    seen = set()
    for i in range(n):
        for count in range(2, min(11, n - 1) + 1):
            chain = points[i : i + count + 1]
            chord = np.linalg.norm(chain[0] - chain[-1]) * g
            if chord < 1.25 or chord > 26:
                continue
            for family, corner in alternatives(chain, g, bearing):
                arc = np.asarray(
                    [chain[0], chain[-1]] if corner is None else [chain[0], corner, chain[-1]]
                )
                # Pin both unaffected ends and keep any polygon openings.
                if corner is not None and np.linalg.norm(corner - chain[0]) * g > 23:
                    continue
                add = (
                    cv2.contourArea(np.vstack((arc, chain[-2:0:-1])).astype("f"), oriented=True)
                    * g
                    * g
                )
                if add < 0.28 or add > min(110, 0.34 * p.area * g * g):
                    continue
                path = np.vstack([arc, points[i + count + 1 : i + n]])
                q = Polygon(path, p.interiors)
                if not q.is_valid or not q.exterior.is_simple:
                    continue
                delta = q - p
                if delta.area * g * g > add + 0.012:
                    continue
                if delta.area * g * g > add + 1e-5:
                    q = p | q
                    if q.geom_type != "Polygon" or len(q.interiors) != len(p.interiors):
                        continue
                if any(
                    not Polygon(x).equals(Polygon(y))
                    for x, y in zip(p.interiors, q.interiors, strict=True)
                ):
                    continue
                # Use the gap endpoints for deduplication, independent of
                # the number of original vertices kept on the straight line.
                key = tuple(round(val * g, 2) for val in (*delta.bounds,)) + (round(add, 2),)
                if key in seen:
                    continue
                seen.add(key)
                lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1) * g
                new = np.diff(arc, axis=0)
                sizes = np.linalg.norm(new, axis=1)
                a = new[0] / sizes[0]
                b = new[-1] / sizes[-1]
                r = (i + count) % n
                support_a = lengths[0] if a @ t[i] > 0.99 else 0
                support_b = lengths[-1] if b @ t[r - 1] > 0.99 else 0
                change = q.hausdorff_distance(p) * g
                if change > 6 or change < 0.19:
                    continue
                geom = dict(
                    chord=chord,
                    area=add,
                    ratio=add / (p.area * g * g),
                    depth=change,
                    meanDepth=add / chord,
                    patches=len(get_parts(delta)),
                    legs=len(arc) - 1,
                    longest=max(sizes) * g,
                    shortest=min(sizes) * g,
                    runGap=lengths.sum() - sizes.sum() * g,
                    supported=min(support_a, support_b),
                    eaves=max(support_a, support_b),
                    axisError=abs(np.sin(2 * (direction(a) - bearing))),
                    turnA=cross(t[i - 1], a),
                    turnB=cross(b, t[r]),
                    links=count,
                    offOld=min(a @ t[i], b @ t[r - 1]),
                    right=max(abs(cross(t[i - 1], a)), abs(cross(b, t[r]))),
                    oldAxis=np.mean(
                        np.abs(
                            np.sin(
                                2
                                * (np.arctan2(np.diff(chain[:, 1]), np.diff(chain[:, 0])) - bearing)
                            )
                        )
                    ),
                    simplify=count - len(arc) + 1,
                )
                yield Span(q, delta, chain, arc, family, {k: float(f) for k, f in geom.items()})


# Fixed evidence maps. No assumed opacity label at a footprint boundary.
def fields(rgb, masks):
    image = rgb.astype("f")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    idx = image[:, :, 1] - 0.54 * image[:, :, 0] - 0.46 * image[:, :, 2]
    fine = cv2.blur(abs(gray - cv2.GaussianBlur(gray, (3, 3), 0)), (5, 5))
    foliage = cv2.blur(
        ((idx > 6) & (image[:, :, 1] > image[:, :, 0]) & (gray < 162)).astype("f"), (5, 5)
    )
    foliage = foliage * (0.35 + 0.65 * np.clip(fine / 6, 0, 1))
    cues = []
    for i in range(3):
        raw = masks["p" + str(i)]
        scores = masks["s" + str(i)]
        take = scores > (0.3 if i != 1 else 0.23)
        if not take.any():
            cues.append(np.zeros(gray.shape, dtype="f"))
        else:
            cues.append(raw[take].max(axis=0).astype("f") / 255)
    roof, cover, tree = cues
    return np.dstack([image, roof, cover, np.maximum(tree, foliage), fine, tree, foliage]).astype(
        "f"
    )


def samples(field, points, g, blind):
    h, w = field.shape[:2]
    where = np.rint(points).astype(int)
    arr = field[where[..., 1].clip(0, h - 1), where[..., 0].clip(0, w - 1)]
    if blind is not None:
        # Feature dropout for the stress test. Use the same intervention on
        # real steps as on damaged corners. Never alter the stored image.
        center, rad = blind
        obscure = ((points - center) ** 2).sum(axis=-1) < (rad / g) ** 2
        arr[obscure] = [41, 56, 39, 0, 0, 0.9, 9, 0.9, 0.9]
    return arr


def profile(path, field, g, blind):
    steps = np.diff(path, axis=0)
    size = np.linalg.norm(steps, axis=1)
    n = steps[:, ::-1] * [1, -1] / size[:, None]
    base = path[:-1, None, :] + steps[:, None, :] * np.linspace(0.05, 0.95, 10)[None, :, None]
    points = (
        base[:, :, None, :]
        + n[:, None, None, :] * np.array([-0.53, -0.24, 0.24, 0.53])[None, None, :, None] / g
    )
    a = samples(field, points, g, blind)
    inside = a[:, :, :2].mean(2)
    outside = a[:, :, 2:].mean(2)
    tree = np.max(a[:, :, :, 5], axis=-1)
    visible = (1 - tree) ** 2
    delta = np.linalg.norm(inside[:, :, :3] - outside[:, :, :3], axis=2)
    change = (delta / 62).clip(0, 1)
    roof = inside[:, :, 3] - outside[:, :, 3]
    fall = inside[:, :, :3].mean(-1) - outside[:, :, :3].mean(-1)
    edge = 0.48 * change + 0.32 * roof + 0.20 * (fall / 60).clip(-1, 1)

    def avg(a):
        return float(np.average(a.mean(1), weights=size))

    weight = avg(visible) + 1.0e-5
    return dict(
        occluded=avg(tree),
        sky=avg(visible),
        fall=avg(visible * fall) / weight,
        edge=avg(edge * visible) / weight,
        contrast=avg(change * visible) / weight,
        step=avg(roof * visible) / weight,
        both=float(
            min(np.mean(edge[0, :3] * visible[0, :3]), np.mean(edge[-1, -3:] * visible[-1, -3:]))
        ),
        strong=float(np.max(np.mean(visible * edge, axis=1))),
        ends=float((tree[0, :2].mean() + tree[-1, -2:].mean()) * 0.5),
        dark=avg(((outside[:, :, :3].mean(2) < 67) & (tree < 0.25)).astype(float)),
    )


def material(field, move, g, shift, blind):
    delta = np.asarray(shift) / g
    before = profile(move.old + delta, field, g, blind)
    after = profile(move.new + delta, field, g, blind)
    # Sample only area newly proposed, excluding unchanged eaves and holes.
    x, y, r, b = np.array(move.added.bounds)
    origin = np.floor([x, y])
    image = np.zeros((int(b - y) + 4, int(r - x) + 4), np.uint8)
    for part in get_parts(move.added):
        if part.geom_type == "Polygon":
            cv2.fillPoly(
                image,
                [
                    np.rint(np.asarray(ring.coords) - origin).astype("i")
                    for ring in [part.exterior, *part.interiors]
                ],
                1,
            )
    yy, xx = np.where(image)
    m = max(1, len(yy) // 420)
    xy = np.stack([xx[::m], yy[::m]], axis=1) + origin + delta
    if not len(xy):
        xy = np.asarray([origin + delta])
    v = samples(field, xy, g, blind)
    clear = 1 - v[:, 5]
    # Support a continuation from visible colour at the two ends. A strong
    # dark fascia against the old edge is counter-evidence to a fill.
    mid = move.old + delta
    near = samples(
        field, mid[:, None] + np.array([[0, 0], [2, 0], [0, -2], [-2, 0], [0, 2]])[None], g, blind
    )
    tones = np.median(near[:, :, :3].reshape(-1, 3), axis=0)
    h, w = field.shape[:2]
    f = dict(
        tree=v[:, 5].mean(),
        leaves=v[:, 8].mean(),
        segTree=v[:, 7].mean(),
        roof=(v[:, 3] * clear).sum() / (clear.sum() + 1.0e-5),
        cover=v[:, 4].mean(),
        texture=v[:, 6].mean(),
        shadow=(v[:, :3].mean(axis=1) < 62).mean(),
        colour=np.mean(np.linalg.norm(v[:, :3] - tones, axis=1) < 45),
        rgbSpread=v[:, :3].std(),
        clipped=(
            (xy[:, 0] < 1) | (xy[:, 1] < 1) | (xy[:, 0] >= w - 1) | (xy[:, 1] >= h - 1)
        ).mean(),
    )
    f.update({"old_" + key: val for key, val in before.items()})
    f.update({"new_" + key: val for key, val in after.items()})
    f.update({"delta_" + key: after[key] - val for key, val in before.items()})
    return {key: round(float(val), 6) for key, val in f.items()}


def sever(p, g, seed):
    """Damage one convex corner, retaining the two ends from which to infer it."""
    v, t, _, d = spans(p)
    valid = [
        i for i in range(len(v)) if cross(t[i - 1], t[i]) > 0.90 and min(d[i - 1], d[i]) * g > 2.35
    ]
    if not valid:
        return None
    rng = np.random.default_rng(seed)
    i = rng.choice(valid)
    previous, corner, following = v[i - 1], v[i], v[(i + 1) % len(v)]
    a = (previous - corner) * rng.uniform(0.24, 0.68)
    b = (following - corner) * rng.uniform(0.24, 0.68)
    a *= min(1, 5.0 / (g * np.linalg.norm(a)))
    b *= min(1, 5.0 / (g * np.linalg.norm(b)))
    arc = [
        [a, b],
        [a, a + b, b],
        [a, 0.55 * a + 0.85 * b, b],
        [a, 0.62 * a + 0.12 * b, 0.13 * a + 0.66 * b, b],
    ][seed % 4]
    q = Polygon(np.vstack([v[:i], corner + np.asarray(arc), v[i + 1 :]]), p.interiors)
    if (
        q.is_empty
        or not q.is_valid
        or q.area < 0.74 * p.area
        or (q - p).area * g * g > 0.01
        or (p.area - q.area) * g * g < 0.58
    ):
        return None
    return q, (corner + 0.25 * (a + b), max(np.linalg.norm(a), np.linalg.norm(b)) * 0.88 * g)


def shadow_return(p, g):
    v, t, _, d = spans(p)
    corners = [
        i for i in range(len(v)) if cross(t[i - 1], t[i]) < -0.8 and min(d[i - 1], d[i]) * g > 0.6
    ]
    if not corners:
        return None
    i = max(corners, key=lambda j: min(d[j - 1], d[j]))
    return v[i], min(3.25, max(1.1, (d[i - 1] + d[i]) * g * 0.28))

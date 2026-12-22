"""Estimate the three exposed edges of a lower roof independently of the contact wall.

Coordinates are image pixels, measurements are in metres. The near edge is
on the original wall. The two returns meet a common far eave at right angles.
"""

import cv2
import numpy as np
from shapely import Polygon

from .roof_lower_selection import draw
from .roof_return_fit import frame

ANGLES = np.arange(-32.0, 33.0, 2.0)
OFF = np.arange(-3.0, 3.01, 0.125)


def samples(a, xy):
    shape = xy.shape[:-1] + a.shape[2:]
    points = np.asarray(xy, "f4").reshape(-1, 1, 2)
    blocks = [
        cv2.remap(a, b, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for b in np.array_split(points, 1 + len(points) // 32000)
    ]
    return np.concatenate(blocks).reshape(shape)


def unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True).clip(0.0001)


def angular_rings(origin, u, v, angle, mid, depth, left, right, offset, g):
    """Intersect two parallel returns with the wall and the proposed outer eave."""
    c = np.cos(np.deg2rad(angle))
    s = np.sin(np.deg2rad(angle))
    direction = c[:, None] * v - s[:, None] * u

    def end(x):
        a = origin + x[:, None] * u / g
        length = depth * c + (x - mid) * s + offset
        return a, a + length[:, None] * direction / g

    a, b = end(left)
    d, e = end(right)
    return np.stack((a, b, e, d), axis=1)


class SampleRoof:
    def __init__(self, rgb, g, surface, origin, spacing, ring):
        self.rgb = rgb
        self.g = g
        self.surface = surface
        self.origin = np.array(origin)
        self.spacing = spacing
        a, b, _, d = ring
        core = (
            a
            + np.linspace(0.19, 0.81, 12)[:, None, None] * (b - a)
            + np.linspace(0.22, 0.78, 11)[None, :, None] * (d - a)
        )
        self.level = np.median(self.elevation(core))
        self.colour = np.median(self.color(core).reshape(-1, 3), axis=0)

    def color(self, pos):
        return samples(self.rgb, pos).astype("f4")

    def elevation(self, pos):
        return samples(self.surface, ((pos + 0.5) * self.g + self.origin) / self.spacing - 0.5)

    def inside(self, points):
        bound = np.array(self.rgb.shape[1::-1]) - 1
        z = ((points + 0.5) * self.g + self.origin) / self.spacing - 0.5
        return (np.minimum(points, bound - points).min(-1) * self.g >= 0.55) & (
            np.minimum(z, np.array(self.surface.shape[1::-1]) - 1 - z).min(-1) * self.spacing
            >= 1.15
        )

    def evidence(self, points, n):
        """One value per sample along a putative eave, with a separate canopy channel."""
        step = n / self.g
        ci = self.color(points - 0.21 * step)
        co = self.color(points + 0.21 * step)
        core = self.color(points - 0.51 * step)

        def dist(x):
            return np.sqrt((x * x).sum(-1))

        diff = dist(ci - co)
        sharp = dist(self.color(points - 0.115 * step) - self.color(points + 0.115 * step))
        roof = dist(ci - self.colour)
        outside = dist(co - self.colour)
        shade = ci[..., 1] - np.maximum(ci[..., 0], ci[..., 2])
        leaf = np.clip((shade - 2.0) / 11.0, 0, 1)
        flat = np.clip(1 - dist(ci - core) / 68.0, 0, 1)
        match = np.exp(-roof / 54.0)
        transition = (0.43 * np.clip(sharp / 65.0, 0, 1) + 0.57 * np.clip(diff / 83.0, 0, 1)) * (
            0.46 + 0.54 * flat
        )
        z_in = self.elevation(points - 0.66 * step)
        z_out = self.elevation(points + 0.75 * step)
        valid = (
            np.isfinite(z_in)
            & np.isfinite(z_out)
            & (abs(z_in - self.level) < 20)
            & (abs(z_out - self.level) < 25)
        )
        support = np.clip(1.0 - np.abs(z_in - self.level) / 1.7, 0, 1)
        drop = np.clip((z_in - z_out - 0.25) / 2.0, 0, 1)
        color_step = np.clip((outside - roof) / 65.0, -0.5, 1)
        # A canopy flush with the roof may hide the drop. Retain the colour
        # break where the inside is roof material and the outside is foliage.
        signal = (
            0.41 * transition
            + 0.18 * color_step
            + 0.12 * match
            + 0.15 * drop
            + 0.10 * support
            + 0.04 * flat
            - 0.23 * leaf
        )
        return np.stack(
            [np.where(valid, signal, -1), transition, match, flat, leaf, drop, support, color_step],
            axis=-1,
        )

    def best(self, start, end, norm, valid, offset, prior):
        f = np.linspace(0.16, 0.84, 13)[:, None]
        points = start[..., None, :] + f * (end - start)[..., None, :]
        values = self.evidence(points, norm[:, None, None, :])[..., 0]
        total = values.mean(-1) - 0.12 * values.std(-1) - 0.023 * np.abs(offset - prior)
        ok = valid & self.inside(start) & self.inside(end) & np.isfinite(total)
        rank = np.where(ok, total, -100.0)
        k = rank.argmax(1)
        return offset[np.arange(len(k)), k], rank.max(1) > -1

    def search(self, p, edge, ring):
        base, u, v, w, d = frame(p, edge, ring, self.g)
        lo, hi, dep = d
        mid = (lo + hi) * 0.5
        c = np.cos(np.deg2rad(ANGLES))[:, None]
        s = np.sin(np.deg2rad(ANGLES))[:, None]
        axis = c * u + s * v
        along = c * v - s * u
        g = self.g
        span = hi - lo
        offset = np.zeros(len(ANGLES))

        def side(x, sign):
            # Compare sides about the middle of the roof so that rotating
            # does not oblige either contact to stay at its previous end.
            positions = np.clip(x + dep * 0.5 * s / c + OFF, 0, w)
            depth = dep * c + (positions - mid) * s + offset[:, None]
            start = base + positions[..., None] * u / g
            end = start + depth[..., None] * along[:, None, :] / g
            ok = (depth >= 1.15) & ((positions - mid) * sign >= min(0.65, span * 0.18))
            return self.best(start, end, axis * sign, ok, positions, x + dep * 0.5 * s / c)

        def front(left, right):
            f = np.broadcast_to(OFF, (len(ANGLES), len(OFF)))

            def far(x):
                depth = dep * c + (x[:, None] - mid) * s + f
                pos = base + x[:, None, None] * u / g + depth[..., None] * along[:, None, :] / g
                return pos, (depth > 1.1) & (depth < 14.0)

            a, ok = far(left)
            b, other = far(right)
            return self.best(a, b, along, ok & other, f, 0)

        left, left_ok = side(lo, -1)
        right, r = side(hi, 1)
        offset, t = front(left, right)
        rings = angular_rings(base, u, v, ANGLES, mid, dep, left, right, offset, g)
        ok = left_ok & r & t & ((right - left) * c.ravel() >= 2.0)
        return rings[ok], ANGLES[ok]

    def inspect(self, rings):
        a, b, c, d = rings.transpose(1, 0, 2)
        along = unit(b - a)
        axis = unit(c - b)
        start = np.stack([a, d, b], axis=1)
        end = np.stack([b, c, c], axis=1)
        n = np.stack([-axis, axis, along], axis=1)
        f = np.linspace(0.09, 0.91, 23)[:, None]
        z = self.evidence(start[:, :, None, :] + f * (end - start)[:, :, None, :], n[:, :, None, :])
        stats = z.mean(2)
        return stats, z[:, :, :, 0].std(2)


def observe(
    p, edge, ring, rgb, g, *, surface, neighbours, origin=(0.0, 0.0), spacing=0.5, seams=()
):
    """Compare each angle with the incumbent and with a re-fitted parallel wall."""
    if (
        neighbours is None
        or surface is None
        or not np.isfinite([g, spacing, *origin]).all()
        or min(g, spacing) <= 0
        or any(p.distance(o) * g <= 1.25 for o in neighbours)
    ):
        return
    q = np.asarray(ring, dtype=float)

    def safe(shape):
        return all(shape.distance(o) * g > 1.25 for o in neighbours) and not any(
            shape.intersects(z) for z in seams
        )

    if draw(p, edge, q) is None or not safe(Polygon(q)):
        return
    _, u, v, _, dims = frame(p, edge, q, g)
    if dims[2] < 1.15 or np.max(np.abs((q[[1, 2]] - q[[0, 3]]) @ u)) * g > 0.01:
        return
    roof = SampleRoof(rgb, g, surface, origin, spacing, q)
    if not np.isfinite(roof.level) or not roof.inside(q).all():
        return
    rings, angles = roof.search(p, edge, q)
    if not (angles == 0).any():
        return
    rings = np.concatenate([q[None], rings])
    stats, dev = roof.inspect(rings)
    # Check the full new contact on a perpendicular transect. A ground-level
    # trough between the buildings rules out a join even for similar materials.
    rail = rings[:, 0:1] + np.linspace(0.09, 0.91, 19)[None, :, None] * (
        rings[:, 3:4] - rings[:, 0:1]
    )
    h = roof.elevation(
        rail[:, :, None, :]
        + np.array([-1.1, -0.6, -0.25, 0.0, 0.25, 0.6, 1.1])[None, None, :, None] * v / g
    )
    gap = (np.minimum(h[:, :, 0], h[:, :, -1]) - h[:, :, 1:-1].min(-1) > 0.8).mean(1)
    step = (h[:, :, 0] - h[:, :, -1] > 0.6).mean(1)
    valid = (
        np.isfinite(stats).all((1, 2))
        & np.isfinite(h).all((1, 2))
        & (np.abs(h - roof.level) < 30).all((1, 2))
        & (stats[:, :, 0].min(1) > -0.5)
    )
    if not valid[0] or not valid[1:][angles == 0].all():
        return
    out = []
    base = Polygon(q)
    for i, (r, angle) in enumerate(zip(rings, np.r_[0, angles], strict=True)):
        if not valid[i]:
            continue
        shape = Polygon(r)
        ratio = shape.area / base.area
        feasible = (
            0.60 <= ratio <= 1.48
            and abs(angle) < 32
            and step[i] >= 0.5
            and gap[i] <= 0.10
            and shape.intersection(base).area >= 0.52 * max(base.area, shape.area)
            and safe(shape)
            and draw(p, edge, r) is not None
        )
        out.append(
            dict(
                angle=float(angle),
                ring=r.tolist(),
                stats=stats[i].tolist(),
                dev=dev[i].tolist(),
                ok=bool(feasible),
                step=float(step[i]),
                gap=float(gap[i]),
            )
        )
    return out

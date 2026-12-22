"""Compare nearby eaves using roof material, corners and optional signed height drops.

This module proposes review geometry only. Inputs share the original photo grid,
with positive y down and coordinates at pixel centres.
"""

import numpy as np
from shapely import Polygon

from . import roof_photo_alignment as optical
from .roof_oblique_eaves import samples
from .roof_return_fit import tree_predict

OFFSETS = np.arange(-20, 21) * 0.1
ZERO = len(OFFSETS) // 2


def frame(p, g, shape):
    # A real return or a second level must never disappear into a rectangular repair.
    if (
        not isinstance(p, Polygon)
        or p.is_empty
        or p.interiors
        or not p.is_valid
        or len(p.exterior.coords) != 5
        or p.has_z
    ):
        return
    xy, n, lengths = optical.outline(p, g)
    if (
        len(n) != 4
        or min(lengths) < 3.0
        or np.abs((n * np.roll(n, 1, axis=0)).sum(1)).max() > 0.115
    ):
        return
    if (np.minimum(xy, np.array(shape[1::-1]) - 1 - xy) * g).min() < 3.35:
        return
    return xy, n, lengths


def strips(box, rgb, g, z=None):
    """Measure a line by its own context. Deliberately omit ID, offset and input width."""
    xy, n, _ = box
    rim = xy[:-1, None] + np.diff(xy, axis=0)[:, None] * np.linspace(0.09, 0.91, 24)[:, None]
    rays = rim[:, :, None] + n[:, None, None] * (np.arange(-32, 33) * 0.1)[:, None] / g
    colours = samples(rgb, rays).astype("f4")
    channels = []

    def band(raw, k):
        return raw[:, :, 12 + k : 53 + k]

    def summarize(trace):
        sectors = trace.reshape(4, 4, 6, -1).mean(2)
        channels.extend([sectors.mean(1), sectors.min(1), sectors.max(1)])

    def contrast(left, right):
        return np.sqrt(np.square(left - right).sum(-1))

    # Compare both sides of a possible break at several scales. The far edge of
    # a cast shadow has a dark band between the candidate and the roof surface.
    for a, b in [(-1, 1), (-3, 3), (-7, 7), (-8, -2), (2, 8), (-5, -1), (1, 5)]:
        first, second = band(colours, a), band(colours, b)
        diff = contrast(first, second)
        summarize(np.clip(diff, 0, 125))
        summarize((second - first).mean(3).clip(-80, 80))
        summarize((diff > 34).astype("f4"))
    for offset in (-6, -2, 2, 6):
        c = band(colours, offset)
        summarize((c.mean(3) < 52).astype("f4"))
        summarize((c[..., 1] - np.maximum(c[..., 0], c[..., 2])).clip(-30, 30))
        summarize(np.abs(c - c.mean(1, keepdims=True)).mean(3))
    optical_features = np.stack(channels, axis=-1)
    if z is None:
        return optical_features
    channels = []
    height = samples(z, rays)
    # Sample in the native height frame. No re-registration to a proposed edge.
    for a, b in [(-4, 4), (-8, 8), (-11, -3), (3, 11), (-8, 0), (0, 8)]:
        dz = band(height, a) - band(height, b)
        summarize(dz.clip(-6, 12))
        summarize((dz > 1.1).astype("f4"))
    return np.concatenate([optical_features, np.stack(channels, axis=-1)], axis=-1)


def scores(x, weights):
    return tree_predict(x.reshape(-1, x.shape[-1]), weights).reshape(x.shape[:2])


def width_change(box, z, g):
    """Signed span change in metres. Common displacement cancels on opposite sides.

    The centre of a drop on a smoothed half-metre surface can be outside the
    optical edge. The typical excess width is measured on the training set.
    """
    xy, n, _ = box
    mid = xy[:-1, None] + np.diff(xy, axis=0)[:, None] * np.linspace(0.14, 0.86, 21)[:, None]
    d = np.arange(-3.5, 3.51, 0.125)
    rays = mid[:, :, None] + n[:, None, None] * d[:, None] / g
    if np.minimum(rays, np.array(z.shape[::-1]) - 1 - rays).min() < 0:
        return np.full(4, np.nan)
    h = samples(z, rays)
    drops = h[:, :, :-6] - h[:, :, 6:]
    at = d[3:-3]
    offset = np.full(4, np.nan)
    for i, grad in enumerate(drops):
        peaks = (grad - 0.14 * abs(at)).argmax(axis=1)
        ok = grad[np.arange(len(grad)), peaks] > 1.0
        hits = at[peaks[ok]]
        if len(hits) >= 13 and np.ptp(np.percentile(hits, [20, 80])) <= 0.75:
            offset[i] = np.median(hits)
    return offset + np.roll(offset, 2)


def evidence(score):
    """Separate the peak at the current gutter from a better parallel line."""
    smoothed = score * 0.6
    smoothed[..., 1:] += score[..., :-1] * 0.2
    smoothed[..., :-1] += score[..., 1:] * 0.2
    rank = smoothed - 0.04 * abs(OFFSETS)
    idx = rank.argmax(axis=-1)
    off = OFFSETS[idx]
    best = np.take_along_axis(smoothed, idx[..., None], axis=-1)[..., 0]
    fixed = smoothed[..., ZERO - 2 : ZERO + 3].max(-1)
    other = np.where(abs(OFFSETS - off[..., None]) > 0.45, rank, -1).max(-1)
    return off, best, fixed, best - fixed, best - other


def select(signals, span, policy):
    off, best, fixed, gain, margin = signals
    contested = (abs(off) >= 0.5) & (best >= 0.42) & (gain >= 0.13)
    anchored = (fixed >= policy["anchor"]) & ~contested
    unique = anchored.sum(axis=-1, keepdims=True) == 3
    # A disagreement in the surface is a veto on stretching the outline.
    # Weak height data leaves the decision to the optical scorer.
    compatible = ~np.isfinite(span) | (
        (abs(span - off) <= 0.60) & (abs(span - off) + 0.12 < abs(span))
    )
    proposal = (
        contested
        & unique
        & compatible
        & (abs(off) >= 0.6)
        & (abs(off) <= 1.65)
        & (best >= policy["peak"])
        & (gain >= policy["gain"])
        & (margin > 0.055)
    )
    return proposal, contested, anchored, compatible


def slide(box, g, i, amount):
    """Move a single eave by intersecting its new line with the two unchanged returns."""
    xy, normal, _ = box
    q = xy[:-1].copy()
    for k, j in ((i, i - 1), ((i + 1) % 4, (i + 2) % 4)):
        end = q[k] - q[j]
        q[k] += end * amount / (g * (normal[i] @ end))
    return Polygon(q)


def original(prior):
    return dict(status=prior["status"], reason=prior["reason"], proposal=prior["proposal"])


def coherent_shift(box, signals):
    """Recover a translation only if all four peaks agree on a single displacement."""
    off, peak, _, gain, _ = signals
    normal = box[1]
    delta = np.linalg.lstsq(normal, off, rcond=None)[0]
    vote = (np.abs(off) >= 0.65) & (gain >= 0.17)
    if (
        (vote & np.roll(vote, 2)).any()
        and 0.6 < np.linalg.norm(delta) < 2.0
        and np.max(abs(normal @ delta - off)) <= 0.29
        and peak.min() > 0.42
        and gain.mean() > 0.16
    ):
        return delta


def propose(p, rgb, g, prior, weights, policy, *, height=None, near=()):
    """A second opinion after the optical check, on the exact same polygon and grid."""
    if prior["status"] == "unavailable" or prior["reason"] == "neighbour conflict":
        return original(prior)
    box = frame(p, g, rgb.shape)
    if box is None:
        return original(prior)
    valid_z = (
        isinstance(height, np.ndarray)
        and height.shape == rgb.shape[:2]
        and height.dtype == np.float32
        and np.isfinite(height).all()
        and 0.6 < np.ptp(height) < 100
    )
    name = "combined" if valid_z else "colour"
    z = height if valid_z else None
    x = strips(box, rgb, g, z)
    signals = evidence(scores(x, weights[name]))
    span = (width_change(box, z, g) - policy["bias"]) if valid_z else np.full(4, np.nan)
    eligible, disputed, anchored, compatible = select(signals, span, policy[name])
    off, best, fixed, _, _ = signals
    details = dict(
        mode=name,
        expected=off.round(2).tolist(),
        strength=best.round(3).tolist(),
        current=fixed.round(3).tolist(),
        span=[round(float(v), 3) if np.isfinite(v) else None for v in span],
    )

    def hold(reason):
        return dict(details, status="review", proposal=None, reason=reason)

    # A shift has equal and opposite projections on parallel eaves. Do not
    # stretch just one end when both ends prefer the same displacement.
    paired = (abs(off) >= 0.5) & (abs(np.roll(off, 2)) >= 0.5)
    sums = abs(off + np.roll(off, 2))
    if prior["status"] == "offset" and anchored.sum() < 3:
        if (paired & (sums > 0.6) & (abs(box[1] @ prior["shift"]) > 0.65)).any():
            return hold("opposite sides disagree")
        return dict(details, **original(prior))
    delta = coherent_shift(box, signals)
    if delta is not None:
        moved = box[0] + delta / g
        new = Polygon(moved)
        if frame(new, g, rgb.shape) is None:
            return hold("clipped shift")
        if any(new.difference(p).intersection(q).area * g**2 > 0.01 for q in near):
            return hold("neighbour conflict")
        return dict(
            details,
            status="offset",
            reason="four eaves agree",
            shift=delta.tolist(),
            proposal=moved.tolist(),
        )
    if (paired & (sums < 0.45)).any():
        return hold("competing translation")
    if eligible.any():
        i = int(eligible.argmax())
        new = slide(box, g, i, off[i])
        if (
            not new.is_valid
            or not 0.66 < new.area / p.area < 1.4
            or frame(new, g, rgb.shape) is None
        ):
            return hold("unsupported return")
        if any(new.difference(p).intersection(q).area * g**2 > 0.01 for q in near):
            return hold("neighbour conflict")
        return dict(
            details,
            status="edge_fit",
            reason="three anchored sides",
            edge=i,
            move=round(float(off[i]), 2),
            proposal=np.asarray(new.exterior.coords).tolist(),
        )
    if prior["status"] in ("edge_fit", "offset") or disputed.any():
        return hold("width conflict" if (disputed & ~compatible).any() else "conflicting eaves")
    return dict(details, **original(prior))

"""Fit a straight, possibly skewed front under shadow. For diagnostic proposals only."""

import numpy as np

from .roof_oblique_eaves import samples
from .roof_wall_sections import join


def fit(p, edge, q, g, rgb, z):
    """Look inside the modelled laser drop for a consistent relative contrast change."""
    q = np.asarray(q, float)
    if z is None or q.shape != (4, 2) or join(p, edge, q) is None:
        return
    a, b, c, d = q
    depth = np.linalg.norm(b - a) * g
    span = np.linalg.norm(c - b) * g
    if depth < 3.5 or span < 3.0 or np.linalg.norm(a + c - b - d) > 0.01:
        return
    if (np.minimum(q, np.array(rgb.shape[1::-1]) - 1 - q) * g).min() < 1.5:
        return
    v = (b - a) * g / depth
    t = np.linspace(0.07, 0.93, 21)
    old = b + t[:, None] * (c - b)
    if np.median(samples(rgb, old - 0.65 * v / g)) > 75:
        return
    # A high surface on the building side, followed by a lower surface
    # beyond the laser front, must be present over most of the span.
    fall = samples(z, old - 0.85 * v / g) - samples(z, old + 1.3 * v / g)
    if (fall > 1.0).mean() < 0.6:
        return
    trial = np.arange(-min(2.0, np.floor(depth * 3) / 8.0), 0.51, 0.125)
    lft, rgt = np.meshgrid(trial, trial)
    keep = abs(lft - rgt) <= 0.33 * span
    lft, rgt = lft[keep], rgt[keep]
    pos = old[None] + (lft[:, None, None] + (rgt - lft)[:, None, None] * t[None, :, None]) * v / g

    def luminance(off):
        return samples(rgb, pos + off * v / g).astype("f4").mean(-1)

    def contrast(a, b):
        return np.clip((a - b) / (a + b + 10), -0.26, 0.26)

    lum = np.stack([luminance(x) for x in [-0.62, -0.34, -0.15, 0.15, 0.34, 0.62]])
    inner, outer = lum[:3].mean(0), lum[3:].mean(0)
    votes = (
        0.50 * contrast(inner, outer)
        + 0.32 * contrast(lum[2], lum[3])
        + 0.18 * contrast(lum[1], lum[4])
    )
    score = votes.mean(1) - 0.15 * votes.std(1) - 0.003 * abs(lft - rgt)
    k = score.argmax()
    prior = score[(lft == 0) & (rgt == 0)][0]
    if (
        max(lft[k], rgt[k]) > 0
        or 0.5 * (lft[k] + rgt[k]) > -0.4
        or score[k] < max(0.07, prior + 0.035)
        or (votes[k] > 0.06).mean() < 0.62
        or np.median(inner[k]) > 80
    ):
        return
    adjusted = q.copy()
    adjusted[1] += lft[k] * v / g
    adjusted[2] += rgt[k] * v / g
    # Refine inward only. A real return must give a consistent contrast
    # polarity along the side, including both the dark and brighter ends.
    axis = (d - a) * g / span
    cuts = []
    for lo, hi, n in [(0, 1, -axis), (3, 2, axis)]:
        rail = adjusted[lo] + np.linspace(0.16, 0.81, 21)[:, None] * (adjusted[hi] - adjusted[lo])
        offsets = np.arange(-0.80, 0.31, 0.05)
        check = rail[:, None, :] + offsets[None, :, None] * n / g

        def lum_at(delta, check=check, n=n):
            return samples(rgb, check + delta * n / g).astype("f4").mean(-1)

        side = 0.65 * contrast(lum_at(-0.17), lum_at(0.17)) + 0.35 * contrast(
            lum_at(-0.34), lum_at(0.34)
        )
        strength = np.maximum(np.mean(side, axis=0), -np.mean(side, axis=0)) - 0.2 * side.std(0)
        peak = int(strength.argmax())
        cut = offsets[peak]
        if (
            cut > -0.10
            or cut <= -0.8
            or strength[peak] < 0.10
            or strength[peak] < strength[16] + 0.015
            or max((side[:, peak] > 0.04).mean(), (side[:, peak] < -0.04).mean()) < 0.7
        ):
            cut = 0.0
        cuts.append(float(cut))
    for delta, x, y in [(-cuts[0], 0, 1), (cuts[1], 3, 2)]:
        adjusted[x] += delta * axis / g
        adjusted[y] += delta * (axis + v * (rgt[k] - lft[k]) / span) / g
    full = join(p, edge, adjusted)
    if full is None:
        return
    return dict(
        part=adjusted.tolist(),
        outline=list(full.exterior.coords),
        side=cuts,
        advance=[float(lft[k]), float(rgt[k])],
        support=float(score[k]),
        prior=float(prior),
        review=True,
    )

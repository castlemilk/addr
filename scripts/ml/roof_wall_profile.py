"""Measure the junction, lower surface and its surroundings independently of the survey."""

import numpy as np

from . import roof_wall_sections as geo
from .roof_oblique_eaves import samples


def eligible(x):
    # Broad search, independent of absolute garage size. Keep the original safety
    # margin on the final drawing, not on these image measurements.
    return (
        x[2] >= 0.23
        and x[60] < 0.5
        and x[66] > 0.65
        and x[76] > 10
        and max(x[15], x[45]) > 0.6
        and x[65] < 0.72
    )


def profiles(p, rgb, g, z, bank):
    """Return indices into the input bank, and one row per compatible proposal."""
    if z is None or not bank or not np.isfinite(z).all() or g <= 0:
        return [], np.empty((0, 0), "f4")
    indices = [j for j, b in enumerate(bank) if eligible(b["x"])]
    if not indices:
        return [], np.empty((0, 0), "f4")
    rows = [bank[j] for j in indices]
    f = np.array([r["x"] for r in rows], "f4")
    rings = [np.array(r["ring"]) for r in rows]
    a, d = np.array([(r[0], r[-1]) for r in rings]).transpose(1, 0, 2)
    u = (d - a) / np.linalg.norm(d - a, axis=1, keepdims=True)
    v = u[:, ::-1] * [1, -1]
    span = np.linalg.norm(d - a, axis=1) * g
    t = np.linspace(0.07, 0.93, 15)[None, :]
    depth = []
    for j, (r, b) in enumerate(zip(rings, rows, strict=True)):
        y = (r - a[j]) @ v[j] * g
        if b["source"] == "step":
            break_at = (r[2] - a[j]) @ u[j] * g
            depth.append(np.where(span[j] * t[0] < break_at, y[1], y[-2]))
        else:
            depth.append(np.full(t.shape[1], y.max()))
    depth = np.array(depth)
    along = span[:, None] * t

    def position(x, y):
        return (
            a[:, None, None, :]
            + (x[..., None] * u[:, None, None, :] + y[..., None] * v[:, None, None, :]) / g
        )

    def rays(offset):
        return position(along[:, :, None], offset)

    y = np.linspace(-2, 2, 17)
    pos = rays(y)
    zc = samples(z, pos)
    c = samples(rgb, pos).astype("f4")
    xfar = rays(depth[:, :, None] + np.array([-0.95, -0.48, -0.25, 0.25, 0.5, 0.95, 1.5, 2.3]))
    hfar = samples(z, xfar)
    cfar = samples(rgb, xfar).astype("f4")
    core = rays(depth[:, :, None] * np.linspace(0.20, 0.80, 7))
    core_h = samples(z, core)
    cc = samples(rgb, core).astype("f4")
    mid = np.median(core_h, axis=2)
    shoulder = zc[:, :, :6].mean(2)
    # Locate the main fall independently on each ray. Look for a second
    # rise out of a gap and for an offset ledge beneath the upper eave.
    diff = zc[:, :, :-2] - zc[:, :, 2:]
    k = diff.argmax(2)
    split = (k - 7) * 0.25
    centre_step = zc[:, :, 5] - zc[:, :, 11]
    offset = zc[:, :, 12] - mid
    fit = zc[:, :, 9:].min(2) - mid
    fall = hfar[:, :, :3].mean(2) - hfar[:, :, 4:7].mean(2)
    rim = mid[:, :, None] - hfar[:, :, 6:]
    values = []

    def add(*args):
        for x in args:
            values.append(np.asarray(x))

    def across(*args):
        for x in args:
            add(np.mean(x, 1), np.std(x, 1), np.sort(x, axis=1)[:, 2], np.sort(x, axis=1)[:, -3])

    across(
        shoulder - mid,
        centre_step,
        split,
        abs(split),
        diff.max(2),
        offset,
        fit,
        np.maximum(0, -diff.min(2)),
        np.ptp(core_h, 2),
        fall,
        rim.mean(2),
    )
    add(
        (abs(split) < 0.51).mean(1),
        (fit < -0.45).mean(1),
        (fit < -0.9).mean(1),
        (offset > 0.7).mean(1),
        (fall > 1.4).mean(1),
        (fall < 0).mean(1),
        np.mean((centre_step > 0.6) & (fit > -0.55) & (abs(offset) < 0.7) & (fall > 1.0), 1),
        (np.ptp(core_h, 2) < 0.35).mean(1),
    )
    # Test both exposed returns separately. A surface can continue into a
    # second building, even if the front appears well supported.
    rails = []
    for side, sgn in ((0, -1), (-1, 1)):
        x = span[:, None, None] * (side == -1) + sgn * np.array([-0.7, -0.3, 0.3, 0.7, 1.4, 2.3])
        loc = position(x, depth[:, side, None, None] * np.linspace(0.16, 0.82, 11)[None, :, None])
        bounds = samples(z, loc)
        side_drop = bounds[:, :, :2].mean(2) - bounds[:, :, 3:].mean(2)
        rails.append(
            np.stack(
                [
                    side_drop.mean(1),
                    side_drop.std(1),
                    (side_drop > 1.0).mean(1),
                    (side_drop < -0.4).mean(1),
                    np.median(bounds[:, :, 0] - bounds[:, :, 2], 1),
                    np.median(bounds[:, :, 0] - bounds[:, :, 5], 1),
                ],
                axis=0,
            )
        )
    for vec in np.sort(rails, axis=0):
        add(*vec)
    # Relative colour changes preserve edges when the wall casts a shadow.
    # A thin dark groove is different from the full side being unlit.
    gray = c.mean(-1)
    surface = cc.mean(-1)

    def smooth_change(arr):
        return np.linalg.norm(arr[:, :, 2:] - arr[:, :, :-2], axis=-1) / (
            np.linalg.norm(arr[:, :, 2:] + arr[:, :, :-2], axis=-1) + 15.0
        )

    grad = smooth_change(c)
    shade = gray[:, :, 6:13].min(2)
    left = gray[:, :, :5].mean(2)
    right = surface.mean(2)
    rgb_diff = np.linalg.norm(c[:, :, :5].mean(2) - cc.mean(2), axis=-1)
    across(
        (np.minimum(left, right) - shade) / (np.maximum(left, right) + 10),
        grad[:, :, 4:11].max(2),
        grad[:, :, 11:].max(2),
        rgb_diff,
        smooth_change(cfar).max(2),
        right,
        surface.std(2),
        smooth_change(cc).mean(2),
    )
    add(
        (right < 65).mean(1),
        (shade < 50).mean(1),
        ((shade < 0.55 * left) & (shade < 0.55 * right)).mean(1),
        ((right < 65) & (abs(offset) < 0.6)).mean(1),
        np.mean(np.abs(mid - np.median(mid, 1)[:, None]), 1),
    )
    # Cross-check the patch against adjacent eave segments, in metres.
    xy = geo.axes(p)
    start = xy[[r["edge"] for r in rows]]
    end = xy[[(r["edge"] + 1) % len(xy) for r in rows]]
    returns = np.sort(
        np.stack([np.linalg.norm(a - start, axis=1), np.linalg.norm(d - end, axis=1)]) * g, axis=0
    )
    add(
        *returns,
        span / depth.mean(1).clip(0.1),
        np.minimum(span, depth.mean(1)),
        np.ptp(depth, axis=1),
    )
    # No IDs, absolute altitudes, map ownership or prior model scores.
    x = np.column_stack([f, *values])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite profile")
    return indices, np.round(x, 4).astype("f4")

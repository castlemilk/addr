"""Measure broad plane changes and compact rooftop fixtures inside a registered eave."""

import cv2
import numpy as np


def describe(reader):
    r = reader
    mask = r.distance > 0.50
    result = []
    rgb = r.rgb.astype(np.float32)
    if mask.sum() < 48:
        mask = r.distance > 0.18
    if mask.sum() < 12:
        return None
    g = r.g
    tone = rgb.mean(2)
    for channel in (tone, rgb[:, :, 1] - rgb[:, :, 0], rgb[:, :, 2] - rgb[:, :, 0]):
        vals = channel[mask]
        quant = np.percentile(vals, [5, 10, 20, 35, 50, 65, 80, 90, 95])
        median = quant[4]
        result.extend([median, *np.diff(quant), np.median(abs(vals - median))])
        for metres in (0.35, 0.85):
            blur = cv2.GaussianBlur(channel, (0, 0), metres / g)
            use = r.distance > min(0.95, metres + 0.30)
            if use.sum() < 16:
                use = mask
            z = blur[use]
            result.extend(np.percentile(z, [10, 25, 75, 90]) - np.median(z))
            high = np.abs(channel - blur)[use]
            result.extend(np.percentile(high, [50, 80, 95]))
    # A fixture occupies an island. Opposing planes give two broad areas separated by a long break.
    sm = cv2.GaussianBlur(tone, (0, 0), 0.36 / g)
    mid = float(np.median(sm[mask]))
    for delta in (8, 16, 28):
        for direction in (-1, 1):
            active = mask & ((sm - mid) * direction > delta)
            _, _, stats, _ = cv2.connectedComponentsWithStats(active.astype(np.uint8), 8)
            sizes = np.sort(stats[1:, cv2.CC_STAT_AREA]) / mask.sum()
            result.extend(
                [
                    float(active.sum() / mask.sum()),
                    sizes[-1] if len(sizes) else 0,
                    sizes[-2] if len(sizes) > 1 else 0,
                ]
            )
    # Test sustained sidedness across independent native runs, away from the eave.
    spans = r.segments
    strength = np.zeros((1, 5))
    if len(spans):
        lengths = np.linalg.norm(np.diff(spans, axis=1)[:, 0], axis=1) * g
        ix = np.argsort(-lengths)[:32]
        spans = spans[ix]
        lengths = lengths[ix]
        dist = r.sample(r.distance, spans, [-0.85, 0.85], 15).min(axis=2)
        wide = r.sample(tone, spans, [-1.15, -0.75, -0.4, 0.4, 0.75, 1.15], 15)
        diff = wide[:, :, 3:].mean(2) - wide[:, :, :3].mean(2)
        direction = np.sign(np.median(diff, axis=1))
        support = np.maximum(np.quantile(diff * direction[:, None], 0.25, axis=1), 0)
        keep = (dist > 0.2).mean(1) >= 0.7
        if keep.any():
            relative = lengths[keep] / (np.sqrt(mask.sum()) * g)
            width = np.abs(diff[keep]).mean(1)
            strength = np.column_stack(
                (
                    relative,
                    relative * support[keep],
                    support[keep],
                    relative * width,
                    (np.abs(diff[keep]) > 12).mean(1),
                )
            )
    result.extend(np.max(strength, axis=0))
    result.extend(np.mean(strength, axis=0))
    # Remove equipment and overhang shadows near the eave before comparing halves of the roof.
    y, x = np.nonzero(mask)
    z = sm[y, x]
    contrast = []
    for theta in r.axis + np.arange(8) * np.pi / 8:
        s = x * np.cos(theta) + y * np.sin(theta)
        for cut in (0.25, 0.5, 0.75):
            a = s <= np.quantile(s, cut)
            if a.all() or not a.any():
                continue
            med = [np.median(z[k]) for k in (a, ~a)]
            spread = 0.5 * (np.median(abs(z[a] - med[0])) + np.median(abs(z[~a] - med[1])))
            contrast.append([abs(med[0] - med[1]), abs(med[0] - med[1]) / (spread + 3)])
    result.extend(np.max(contrast, axis=0) if contrast else [0, 0])
    result.extend([mask.sum() * g * g, r.roof.area * g * g])
    return np.asarray(result, np.float32)


def appearance(views):
    raw = [describe(r) for r in views]
    if any(x is None for x in raw):
        return None
    x = np.stack(raw)
    return np.r_[x.mean(0), np.ptp(x, axis=0)].astype(np.float32)

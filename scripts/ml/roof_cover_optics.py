"""Check the three free edges and the interior of an attached roof in a native aerial."""

import hashlib

import cv2
import numpy as np


def observe(image, corners, g):
    a, b, c, d = corners
    width = min(np.linalg.norm(a - d), np.linalg.norm(b - c))
    depth = min(np.linalg.norm(b - a), np.linalg.norm(c - d))
    if width < 7 or depth < 8:
        return None
    pad = int(np.ceil(0.35 / g)) + 2
    left, top = np.floor(corners.min(axis=0)).astype(int) - pad
    right, bottom = np.ceil(corners.max(axis=0)).astype(int) + pad + 1
    if left < 0 or top < 0 or right > image.width or bottom > image.height:
        return None
    rgb = np.asarray(image.crop((left, top, right, bottom)).convert("RGB"))

    def sample(xy):
        coords = np.asarray(xy - [left, top], dtype=np.float32)
        return cv2.remap(rgb, coords, None, cv2.INTER_LINEAR).astype(float)

    def point(u, t):
        return (1 - t) * ((1 - u) * b + u * c) + t * ((1 - u) * a + u * d)

    # Sample at native spacing. Gutters, flashing and the wall joint are outside the core.
    u = np.linspace(0.24, 0.76, max(5, round(0.52 * width)))[None, :, None]
    t = np.linspace(0.24, 0.76, max(5, round(0.52 * depth)))[:, None, None]
    core = sample(point(u, t))
    gray = core.mean(axis=2)
    red, green, blue = core.transpose(2, 0, 1)
    usable = (gray > 45) & (gray < 233) & (green <= 1.1 * np.maximum(red, blue) + 3)
    spread = np.ptp(np.quantile(gray, [0.08, 0.92]))
    profile = np.median(gray, axis=0)
    stripe = np.max(abs(profile[1:-1] - (profile[2:] + profile[:-2]) / 2))
    half = len(profile) // 2
    across = abs(np.median(profile[:half]) - np.median(profile[-half:]))

    edges = []
    for start, stop, inward in ((a, b, d - a), (b, c, a - b), (c, d, b - c)):
        width_px = np.linalg.norm(inward)
        normal = inward / width_px
        along = np.linspace(0.18, 0.82, max(5, round(0.64 * np.linalg.norm(stop - start))))
        rim = start + along[:, None] * (stop - start)
        # Equal distances on both sides avoid rewarding one bright gutter pixel.
        offset = min(0.25 / g, 0.2 * width_px)
        bands = sample(rim[:, None] + np.array([-offset, offset])[None, :, None] * normal)
        change = np.linalg.norm(bands[:, 1] - bands[:, 0], axis=1)
        edges.append(round(float(np.quantile(change, 0.35)), 2))

    # A native grid shared by both registered photos lets us test a shadow at
    # exactly the same location in the other exposure. It never enters the drawing.
    us = np.linspace(0.08, 0.92, max(5, round(0.84 * width)))[None, :, None]
    ts = np.linspace(0.08, 0.92, max(5, round(0.84 * depth)))[:, None, None]
    sheet = sample(point(us, ts))
    return dict(
        nativeWidthPx=round(float(width), 1),
        pixelSizeM=round(g, 4),
        usableShare=float(usable.mean()),
        interiorSpread=round(float(spread), 2),
        stripeContrast=round(float(stripe), 2),
        halfContrast=round(float(across), 2),
        edgeContrast=edges,
        sampleDigest=hashlib.sha256(sheet.astype("uint8").tobytes()).hexdigest(),
    ), sheet


def clear_core(obs):
    return (
        obs["usableShare"] >= 0.92
        and obs["interiorSpread"] <= 24
        and obs["stripeContrast"] <= 6
        and obs["halfContrast"] <= 8
    )


def uniform_strip(strip):
    # Isolated bright gutter ends should not defeat the comparison. A sustained
    # thin crease is still visible in the cross-section even if it occupies <5%.
    profile = np.median(strip, axis=0)
    stripe = abs(profile[1:-1] - (profile[:-2] + profile[2:]) / 2)
    return (
        np.ptp(np.quantile(strip, [0.05, 0.95])) <= 38
        and np.ptp(np.quantile(profile, [0.05, 0.95])) <= 21
        and np.max(stripe) <= 14
    )


def edge_shadow(sheet, clear, g):
    """A straight, edge-attached dark band that disappears at the same pixels on another date."""
    # The near edge touches the parent roof. A change there could be a genuine height step.
    for free_edge, dark, bright in (
        ("end", sheet, clear),
        ("left", sheet.transpose(1, 0, 2), clear.transpose(1, 0, 2)),
        ("right", sheet.transpose(1, 0, 2)[::-1], clear.transpose(1, 0, 2)[::-1]),
    ):
        depth, width = dark.shape[:2]
        margin = max(1, round(0.12 * width))
        # Exclude the opposite eave or wall joint from the unshaded roof sample.
        end = depth - max(1, round(0.12 * depth))
        field = dark[:end, margin:-margin].mean(axis=2)
        reference = bright[:end, margin:-margin].mean(axis=2)
        if min(field.shape) < 7:
            continue
        for cut in range(3, min(round(0.44 * depth), int(1.0 / g)) + 1):
            shade, light = field[: cut - 1], field[cut + 1 :]
            if len(light) < 4:
                continue
            jump = np.median(light, axis=0) - np.median(shade, axis=0)
            earlier = np.median(reference[cut + 1 :], axis=0) - np.median(
                reference[: cut - 1], axis=0
            )
            if np.mean((jump >= 24) & (abs(earlier) <= 14)) < 0.8:
                continue
            change = np.diff(field, axis=0)
            strongest = np.argmax(change, axis=0)
            if np.mean((abs(strongest - (cut - 1)) <= 1) & (change.max(axis=0) >= 11)) < 0.75:
                continue
            # Both halves must be clear of other long lines or a second face.
            if not uniform_strip(shade) or not uniform_strip(light):
                continue
            rgb = dark[cut + 1 : end, margin:-margin]
            r, green, b = rgb.transpose(2, 0, 1)
            if np.mean((light > 45) & (light < 233) & (green <= 1.1 * np.maximum(r, b) + 3)) >= 0.9:
                return free_edge
    return None

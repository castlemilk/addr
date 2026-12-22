"""Optional image-only valley review from actual finer pixels, registered to the signed original."""

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from shapely import contains_xy
from shapely.affinity import affine_transform

from . import fold_retrace as base
from . import fold_valleys
from .tiles import lonlat_to_tile_xy


def crop_for(roof, photo, gsd):
    pad = int(np.ceil(2.5 / gsd))
    a = np.maximum(np.floor(roof.bounds[:2]).astype(int) - pad, 0)
    b = np.minimum(np.ceil(roof.bounds[2:]).astype(int) + pad, photo.size)
    return tuple(map(int, (*a, *b)))


def registered_detail(scene, photo, roof, gsd, cache=None):
    if not 35 <= roof.area * gsd**2 <= 1600:
        return None
    bounds = crop_for(roof, photo, gsd)
    original = photo.crop(bounds).convert("RGB")
    if 0.075 <= gsd < 0.17:
        return (
            original,
            np.array(bounds[:2]),
            1.0,
            {
                "source": "native",
                "scaleMPerPixel": gsd,
                "sha256": hashlib.sha256(original.tobytes()).hexdigest(),
            },
        )
    region = scene.get("region") or {}
    geo = region.get("bounds")
    zoom = region.get("imagery_zoom")
    provider = region.get("provider")
    if not (
        0.19 <= gsd <= 0.32
        and isinstance(geo, list)
        and len(geo) == 4
        and provider in ("google", "esri")
        and type(zoom) is int
        and 0 <= zoom < 20
    ):
        return None
    origin = np.array(lonlat_to_tile_xy(geo[0], geo[3], zoom)) * 256
    corner = np.array(lonlat_to_tile_xy(geo[2], geo[1], zoom)) * 256
    if (
        not np.allclose(corner - origin, photo.size, rtol=0, atol=0.03)
        or np.max(abs(origin - origin.round())) > 0.03
    ):
        return None
    root = (
        (cache if cache is not None else Path(__file__).resolve().parents[2] / "data/imagery")
        / provider
        / str(zoom + 1)
    )
    left, top, right, bottom = (np.array(bounds) + np.tile(origin.round().astype(int), 2)) * 2
    image = Image.new("RGB", (int(right - left), int(bottom - top)))
    h = hashlib.sha256()
    try:
        for x in range(left // 256, (right - 1) // 256 + 1):
            for y in range(top // 256, (bottom - 1) // 256 + 1):
                raw = (root / f"{x}_{y}.jpg").read_bytes()
                h.update(hashlib.sha256(raw).digest())
                with Image.open(io.BytesIO(raw)) as tile:
                    if tile.size != (256, 256):
                        return None
                    image.paste(tile.convert("RGB"), (x * 256 - left, y * 256 - top))
    except (OSError, UnidentifiedImageError):
        return None
    ref = np.asarray(original.convert("L"))
    lower = np.asarray(image.resize(original.size, Image.Resampling.LANCZOS).convert("L"))
    try:
        corr, warp = cv2.findTransformECC(
            ref,
            lower,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5),
        )
    except cv2.error:
        return None
    shift = warp[:, 2]
    if (
        not np.isfinite(corr)
        or corr < 0.86
        or not np.isfinite(shift).all()
        or np.linalg.norm(shift) * gsd > 0.45
    ):
        return None
    # ECC maps original pixels into the finer image at original scale. Require local agreement
    # across the crop so an attractive fit to the surrounding ground alone can't move the roof.
    aligned = cv2.warpAffine(
        lower,
        warp,
        original.size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    agreements = []
    for a, b in zip(np.array_split(ref, 2), np.array_split(aligned, 2), strict=True):
        for u, v in zip(np.array_split(a, 2, axis=1), np.array_split(b, 2, axis=1), strict=True):
            if min(u.std(), v.std()) > 4:
                agreements.append(np.corrcoef(u.ravel(), v.ravel())[0, 1])
    if len(agreements) < 3 or min(agreements) < 0.70:
        return None
    return (
        image,
        np.array(bounds[:2]) - shift,
        2.0,
        {
            "source": provider,
            "zoom": zoom + 1,
            "scaleMPerPixel": gsd / 2,
            "sha256": h.hexdigest(),
            "registrationCorrelation": round(float(corr), 4),
            "shiftPixels": shift.round(4).tolist(),
        },
    )


def review(detail, roof, gsd, trace):
    photo, origin, factor, provenance = detail
    p, _ = fold_valleys.checkpoint()
    reviews = []
    for scale in sorted({factor, gsd / 0.2359375}, reverse=True):
        size = np.maximum(1, np.rint(np.array(photo.size) * scale / factor)).astype(int)
        view = (
            photo
            if tuple(size) == photo.size
            else photo.resize(tuple(size), Image.Resampling.LANCZOS)
        )
        ratio = size * factor / np.array(photo.size)
        offset = (0.5 - origin) * ratio - 0.5
        poly = affine_transform(roof, [ratio[0], 0, 0, ratio[1], *offset])
        resolution = gsd / np.sqrt(np.prod(ratio))
        points, x, _ = fold_valleys.candidates(view, poly, resolution)
        if not len(points):
            continue
        rows = fold_valleys.features(view, poly, resolution, points, x)
        score = base.probabilities(rows, p)[:, 1]
        length, _, normal = base._directions(points)
        stations = points[:, :1] + np.linspace(0.1, 0.9, 9)[None, :, None] * (
            points[:, 1:] - points[:, :1]
        )
        a, b = stations + normal[:, None] / resolution, stations - normal[:, None] / resolution
        inside = (
            contains_xy(poly, a[..., 0], a[..., 1]) & contains_xy(poly, b[..., 0], b[..., 1])
        ).sum(axis=1) >= 5
        for i in np.flatnonzero(
            (score >= p["thresholds"][1]) & inside & (length * resolution >= 1.7)
        ):
            line = (points[i] - offset) / ratio
            reviews.append((float(score[i]), line))
    typed_valleys = [np.asarray(r["points"]) for r in trace["lines"] if r["kind"] == "valley"]
    existing = [
        np.asarray(r["points"]) for r in trace["visibleSeams"] if r.get("possibleKind") == "valley"
    ]
    chosen = []
    for score, line in sorted(reviews, key=lambda pair: -pair[0]):
        if base._redundant(line, typed_valleys + existing, gsd):
            continue
        existing.append(line)
        chosen.append(
            {
                "id": f"detail-valley-{len(chosen) + 1}",
                "possibleKind": "valley",
                "source": "finerAerial",
                "points": line.round(3).tolist(),
                "score": round(score, 4),
            }
        )
    return {
        **trace,
        "detailImagery": provenance,
        "visibleSeams": [
            *chosen,
            *[
                r
                for r in trace["visibleSeams"]
                if r.get("possibleKind") == "valley"
                or not base._redundant(
                    np.asarray(r["points"]), [np.asarray(s["points"]) for s in chosen], gsd
                )
            ],
        ],
    }

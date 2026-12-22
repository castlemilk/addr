"""Recognise one continuous roof face from its material and the support for a proposed pitched layout."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np

SIZE = 80
# graph_appearance emits 20 mean, 60 quantile, 20 maximum, 4 size and 12 face features.
PEAK_NATIVE_SUPPORT = 89
FACET_CONTRAST = 105
PHOTO_CHECKS = [PEAK_NATIVE_SUPPORT, FACET_CONTRAST]
VERSION = "single-plane-aerial-v1"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")


def photo_patch(reader):
    """Rotate the eaves into a common frame while retaining roof proportions and a thin margin."""
    v = np.array([np.cos(reader.axis), np.sin(reader.axis)])
    axes = np.array([v, [-v[1], v[0]]])
    bounds = reader.ring @ axes.T
    if np.ptp(bounds[:, 1]) > np.ptp(bounds[:, 0]):
        axes = np.stack([axes[1], -axes[0]])
        bounds = reader.ring @ axes.T
    span = np.ptp(bounds, axis=0).max()
    factor = (SIZE - 9) / max(span, 1)
    middle = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
    affine = np.column_stack([factor * axes, (SIZE - 1) / 2 - factor * middle])
    rgb = cv2.warpAffine(
        reader.rgb,
        affine,
        (SIZE, SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )

    def project(points):
        return np.rint(np.asarray(points) @ affine[:, :2].T + affine[:, 2]).astype(np.int32)

    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(mask, [project(reader.ring)], 255)
    for h in reader.roof.interiors:
        cv2.fillPoly(mask, [project(h.coords)], 0)
    rgb[cv2.dilate(mask, np.ones((7, 7), np.uint8)) == 0] = 128
    return np.dstack([rgb, mask])


def line_appearance(reader, paths):
    """Persistent shade changes, local rim strength and the length independently traced in pixels."""
    if not len(paths):
        return np.empty((0, 12))
    d = paths[:, 1] - paths[:, 0]
    size = np.linalg.norm(d, axis=1)
    u = d / np.maximum(size[:, None], 1e-6)
    normal = u[:, ::-1] * [-1, 1]
    traces = []
    offsets = [-1.3, -0.95, -0.63, -0.32, -0.14, 0, 0.14, 0.32, 0.63, 0.95, 1.3]
    for shift in (0, -0.28, 0.28):
        line = paths + shift / reader.g * normal[:, None]
        x = reader.sample(reader.rgb, line, offsets, 17)
        z = x.mean(axis=3)
        a = np.median(x[:, :, :3], axis=2)
        b = np.median(x[:, :, -3:], axis=2)
        direction = np.median(a - b, axis=1)
        along = ((a - b) * direction[:, None]).sum(axis=2) / np.maximum(
            np.linalg.norm(direction, axis=1)[:, None], 1.0
        )
        background = (np.ptp(z[:, :, :3], axis=2) + np.ptp(z[:, :, -3:], axis=2)) * 0.5
        grad = np.abs(np.diff(z[:, :, 3:8], axis=2)).max(axis=2)
        rim = z[:, :, 4:7].mean(axis=2) - 0.5 * (z[:, :, 2] + z[:, :, -3])
        traces.append(
            np.column_stack(
                [
                    np.quantile(along, 0.25, axis=1),
                    np.median(along, axis=1),
                    (along > 13).mean(axis=1),
                    np.quantile(grad - background * 0.45, 0.25, axis=1),
                    np.median(grad - background * 0.45, axis=1),
                    np.abs(np.median(rim, axis=1)),
                    (np.abs(rim) > 9).mean(axis=1),
                    np.quantile(np.abs(rim), 0.25, axis=1),
                ]
            )
        )
    continuous = np.maximum.reduce(traces)
    observed = np.zeros((len(paths), 2))
    if len(reader.segments):
        delta = reader.segments[:, 1] - reader.segments[:, 0]
        seg = delta / np.linalg.norm(delta, axis=1)[:, None]
        t = np.linspace(0.08, 0.92, 17)
        for i in range(len(paths)):
            aligned = reader.segments[abs(seg @ u[i]) > 0.978]
            if not len(aligned):
                continue
            rel = aligned - paths[i, 0]
            side = np.abs(rel @ normal[i]).max(axis=1) * reader.g
            ext = (rel @ u[i]) / max(size[i], 1.0e-6)
            cover = (t[:, None] >= ext.min(axis=1) - 0.025) & (
                t[:, None] <= ext.max(axis=1) + 0.025
            )
            observed[i] = [
                cover[:, side < distance].any(axis=1).mean() for distance in (0.30, 0.60)
            ]
    within = reader.sample(reader.distance, paths, [-0.5, 0.5], 17).min(axis=2) > 0.18
    return np.column_stack((continuous, observed, size * reader.g, within.mean(axis=1)))


def region_evidence(r, lines):
    """How much of the roof's colour and shade is explained by the proposed faces?"""
    domain = (r.distance > max(0.28, 1.5 * r.g)).astype(np.uint8)
    separate = domain.copy()
    for a, b in lines:
        cv2.line(
            separate,
            tuple(np.rint(a).astype(int)),
            tuple(np.rint(b).astype(int)),
            0,
            max(2, round(0.45 / r.g)),
        )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(separate, connectivity=4)
    keep = np.flatnonzero((stats[:, 4] >= max(8, 0.75 / r.g**2)) & (np.arange(count) > 0))
    yy, xx = np.nonzero(np.isin(labels, keep))
    if len(xx) < 16 or len(keep) < 2:
        return np.zeros(12)
    tone = r.rgb[yy, xx].astype(float)
    gray = tone.mean(axis=1)
    selected = labels[yy, xx]
    # Discount smooth illumination gradients and point-like highlights when comparing facets.
    xy = np.column_stack(
        (
            (xx - xx.mean()) / max(1, np.std(xx)),
            (yy - yy.mean()) / max(1, np.std(yy)),
            np.ones(len(xx)),
        )
    )
    out = []
    for value in (gray, tone[:, 1] - tone[:, 0], tone[:, 2] - tone[:, 0]):
        lo, hi = np.percentile(value, [9, 91])
        z = np.clip(value, lo, hi)
        weights = np.ones(len(z))
        for _ in range(2):
            coef = np.linalg.lstsq(xy * weights[:, None], z * weights, rcond=None)[0]
            err = z - xy @ coef
            weights = np.minimum(1.0, (2.5 + np.median(abs(err))) / np.maximum(0.01, abs(err)))
        means = np.array([np.median(err[selected == j]) for j in keep])
        mass = stats[keep, 4] / stats[keep, 4].sum()
        var = np.sum(mass * (means - means @ mass) ** 2)
        restored = np.zeros(count)
        restored[keep] = means
        out.extend(
            [
                np.sqrt(var),
                var / max(10, np.mean(err**2)),
                np.ptp(means),
                np.median(abs(err - restored[selected])),
            ]
        )
    return np.array(out)


def graph_appearance(r, p):
    lines = (p - r.origin) * r.scale
    length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    normal = (lines[:, 1] - lines[:, 0])[:, ::-1] * [-1, 1] / np.maximum(length[:, None], 1e-6)
    nearby = np.concatenate(
        [lines, lines + 0.95 / r.g * normal[:, None], lines - 0.95 / r.g * normal[:, None]]
    )
    core, one, two = np.split(line_appearance(r, nearby), 3)
    specific = core[:, :10] - (one[:, :10] + two[:, :10]) / 2
    valid = core[:, 11] > 0.65
    if not valid.any():
        valid[:] = True
    weight = np.maximum(length[valid], 1)
    values = np.column_stack([core[:, :10], specific])[valid]
    # A vent on one arm cannot explain the majority of the proposed ridge network.
    result = np.r_[
        np.average(values, axis=0, weights=weight),
        np.quantile(values, [0.20, 0.55, 0.82], axis=0).ravel(),
        np.max(values, axis=0),
        np.mean(core[valid, 9] > 0.5),
        np.sum(core[valid, 9] * weight) / weight.sum(),
        len(lines),
        np.sum(length) * r.g,
        region_evidence(r, lines),
    ]
    return result.astype(np.float32)


def rectangularity(roof, g):
    if roof.is_empty or not roof.is_valid or roof.geom_type != "Polygon" or len(roof.interiors):
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rect = roof.minimum_rotated_rectangle
    return float(roof.area / rect.area) if rect.area > 0 else 0.0


def texture(patch):
    gray = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask = cv2.erode(patch[:, :, 3], np.ones((5, 5), np.uint8)) > 0
    if mask.sum() < 32:
        return np.zeros(56)
    out = []
    for blur in (0.65, 1.45, 3.4):
        base = cv2.GaussianBlur(gray, (0, 0), blur)
        x = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3) / 8
        y = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3) / 8
        xx, yy, xy = [cv2.GaussianBlur(v, (0, 0), 2.3) for v in (x * x, y * y, x * y)]
        energy = xx + yy
        coherence = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (energy + 1.2)
        for v in (np.sqrt(energy), coherence, abs(gray - base)):
            out.extend(np.percentile(v[mask], [25, 60, 85]))
        out.extend(
            [
                np.mean((coherence[mask] > 0.65) & (energy[mask] > 10)),
                np.sqrt(np.mean(energy[mask])),
            ]
        )
    hf = gray - cv2.GaussianBlur(gray, (0, 0), 2.5)
    for axis in (0, 1):
        a = []
        for step in (1, 2, 3, 4, 5, 7):
            valid = mask & np.roll(mask, step, axis=axis)
            prod = hf * np.roll(hf, step, axis=axis)
            a.append(float(np.sum(prod[valid]) / (1.0 + np.sum(hf[valid] ** 2))))
        out.extend(a)
    # Proportion in long line-like structures versus compact shadows and equipment.
    edges = cv2.Canny(gray.astype(np.uint8), 25, 75)
    edges[~mask] = 0
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    lengths = sorted([cv2.arcLength(c, False) for c in contours], reverse=True)
    out.extend(
        [
            sum(lengths) / mask.sum(),
            sum(v > 18 for v in lengths),
            sum(v > 35 for v in lengths),
            sum(lengths[:3]) / np.sqrt(mask.sum()),
        ]
    )
    tones = patch[:, :, :3][mask].astype(float)
    for v in (tones[:, 1] - tones[:, 0], tones[:, 2] - tones[:, 0]):
        out.extend(np.percentile(v, [20, 50, 80]))
    out.append(float(mask.mean()))
    return np.asarray(out)


def across_dates(primary, peer):
    mask = cv2.erode(primary[:, :, 3], np.ones((5, 5), np.uint8))
    if peer is None or np.count_nonzero(mask) < 100:
        return np.zeros(25)
    a, b = [cv2.cvtColor(p[:, :, :3], cv2.COLOR_RGB2GRAY) for p in (primary, peer)]
    points = cv2.goodFeaturesToTrack(a, 180, 0.005, 2.3, mask=mask)
    if points is None or len(points) < 6:
        return np.zeros(25)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(11, 11), maxLevel=2)
    if q is None or ok is None:
        return np.zeros(25)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(11, 11), maxLevel=2)
    if back is None or valid is None:
        return np.zeros(25)
    keep = (
        ok.ravel().astype(bool)
        & valid.ravel().astype(bool)
        & (np.linalg.norm(back - points, axis=2).ravel() < 0.7)
    )
    if keep.sum() < 6:
        return np.zeros(25)
    orig = points[keep, 0].astype(float)
    dest = q[keep, 0].astype(float)
    design = np.column_stack((orig, np.ones(len(orig))))
    weights = np.ones(len(orig))
    offset = dest - orig
    for _ in range(3):
        affine = np.linalg.lstsq(design * weights[:, None], offset * weights[:, None], rcond=None)[
            0
        ]
        err = np.linalg.norm(offset - design @ affine, axis=1)
        weights = np.minimum(1.0, (0.16 + np.median(err)) / np.maximum(err, 0.01))
    y, x = np.nonzero(mask)
    pos = np.column_stack([x, y, np.ones(len(x))])
    warp = pos @ affine + pos[:, :2]
    colour = (
        cv2.remap(
            b, warp.astype("f")[None, :, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        .ravel()
        .astype(float)
    )
    old = a[y, x].astype(float)
    shade = (colour - np.median(colour)) / (np.std(colour) + 8) - (old - np.median(old)) / (
        np.std(old) + 8
    )
    val = [
        1.0,
        len(orig) / max(1, len(points)),
        *np.percentile(err, [25, 50, 75, 90]),
        *np.percentile(np.linalg.norm(offset - np.median(offset, axis=0), axis=1), [50, 80, 95]),
        *affine[:2].ravel(),
    ]
    for proj in (x, y, x + y, x - y):
        bands = np.quantile(proj, [0, 0.33, 0.66, 1])
        med = [
            np.median(shade[(proj >= lo) & (proj <= hi)])
            for lo, hi in zip(bands[:-1], bands[1:], strict=True)
        ]
        val.extend([np.ptp(med), np.std(med)])
    val.extend([np.mean(abs(shade)), np.quantile(abs(shade), 0.85), np.std(old), np.std(colour)])
    return np.asarray(val)


def material(patches):
    desc = np.stack([texture(p) for p in patches])
    return np.r_[
        desc.mean(axis=0),
        np.ptp(desc, axis=0),
        across_dates(patches[0], patches[-1] if len(patches) > 1 else None),
    ].astype(np.float32)


def eligible(graph, roof, g):
    lines = graph.get("lines") or []
    if (
        not lines
        or graph.get("heightSource")
        or graph.get("manual_template")
        or graph.get("geometry_reviewed")
        or graph.get("roof_line_edits")
        or graph.get("roof_geometry_source") == "reviewer-template"
        or graph.get("visibleSeams")
        or graph.get("terraceSteps")
        or graph.get("roofAttachments")
    ):
        return False
    return (
        graph.get("terraceModel", {}).get("evidence") == "aerial"
        and rectangularity(roof, g) >= 0.72
        and len(roof.simplify(0.20 / g).exterior.coords) <= 25
        and all(
            line.get("source") == "pitched layout for review" and len(line.get("points", [])) >= 2
            for line in lines
        )
    )


def outside_continuity(reader):
    """Compare material across long supplied eaves and look for other coherent interior seams."""
    r = reader
    length = np.linalg.norm(r.edges[:, 1] - r.edges[:, 0], axis=1)
    edges = r.edges[length >= max(1.7 / r.g, 0.18 * np.sqrt(r.roof.area))]
    if not len(edges):
        return np.zeros(44)
    rgb = r.sample(r.rgb, edges, [-0.98, -0.72, -0.46, -0.22, 0, 0.22, 0.46, 0.72, 0.98], 19)
    a = np.median(rgb[:, :, :3], axis=2)
    b = np.median(rgb[:, :, -3:], axis=2)
    inner = np.linalg.norm(rgb[:, :, 0] - rgb[:, :, 2], axis=2)
    outer = np.linalg.norm(rgb[:, :, -1] - rgb[:, :, -3], axis=2)
    diff = np.linalg.norm(a - b, axis=2)
    grey = rgb.mean(axis=3)
    rim = np.abs(grey[:, :, 4] - 0.5 * (grey[:, :, 2] + grey[:, :, 6]))
    ratio = diff / (9.0 + (inner + outer) * 0.5)
    contrast = np.column_stack(
        [
            np.median(diff, axis=1),
            np.quantile(diff, 0.75, axis=1),
            np.median(ratio, axis=1),
            (ratio < 1.35).mean(axis=1),
            (rim < 10).mean(axis=1),
            ((ratio < 1.35) & (rim < 13)).mean(axis=1),
        ]
    )
    out = list(np.quantile(contrast, [0, 0.25, 0.5, 1], axis=0).ravel())
    # An unrelated real gable or ridge can invalidate the flat hypothesis even if the template is misplaced.
    paths = r.segments
    if len(paths):
        size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
        paths = paths[np.argsort(-size, kind="stable")[:30]]
        f = line_appearance(r, paths)
        keep = (f[:, 11] >= 0.85) & (f[:, 10] >= max(2, 0.14 * np.sqrt(r.roof.area) * r.g))
        far = r.sample(r.distance, paths, [0], 13)[:, :, 0]
        keep &= (far > 0.85).mean(axis=1) > 0.52
        if keep.any():
            p = paths[keep]
            f = f[keep]
            direction = r.alignment(p)
            for group in (f, f[direction > 0.50]):
                if not len(group):
                    out.extend(np.zeros(10))
                    continue
                n = group[:, 10] / (np.sqrt(r.roof.area) * r.g)
                # Largest long, sustained photographic break rather than a single point on a vent.
                for c in [
                    np.maximum(0, group[:, 0]) * n,
                    group[:, 2] * n,
                    group[:, 3] * n,
                    n,
                    group[:, 5] * n,
                ]:
                    out.extend([np.max(c), np.quantile(c, 0.75)])
            return np.array(out)
    return np.r_[out, np.zeros(20)]


def layout_features(description, material_features, perimeter):
    return np.r_[description, material_features, perimeter].astype(np.float32)


def support_summary(description):
    # Peak over distinct captures; the descriptor stores means and ranges for up to two.
    # Offset 89 is the maximum image-traced fraction; offset 105 is the grey region contrast.
    n = (len(description) - 1) // 2
    return description[PHOTO_CHECKS] + 0.5 * description[n + np.asarray(PHOTO_CHECKS)]


@cache
def registered():
    import hashlib
    import json

    card = json.loads(CARD.read_bytes())
    path = CARD.with_name(f"{VERSION}.{card['weightsSha256'][:12]}.npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["weightsSha256"]
    ):
        raise ValueError("Single-plane weights do not match their registered release")
    with np.load(path, allow_pickle=False) as packed:
        return card, dict(packed)


def supported_plane(readers, lines, rect, policy, weights):
    """Require the two learned tests and independent pixel evidence to agree across captures."""
    from .roof_local_terraces import predict_head

    if not readers or rect < policy["rectangularityMin"]:
        return None
    geometry = np.asarray([[line["points"][0], line["points"][-1]] for line in lines], float)
    if geometry.shape != (len(lines), 2, 2) or not np.isfinite(geometry).all():
        return None
    desc = np.stack([graph_appearance(view, geometry) for view in readers])
    alignment, variance = desc[:, PHOTO_CHECKS].max(axis=0)
    if alignment > policy["alignmentMax"] or variance > policy["facetContrastMax"]:
        return None
    patches = [photo_patch(view) for view in readers]
    edges = np.stack([outside_continuity(view) for view in readers])
    # Training captures are single images or registered pairs. Every additional date must agree.
    votes = []
    for i in range(1, max(len(readers), 2)):
        indices = [0, i] if len(readers) > 1 else [0]
        mat = material([patches[j] for j in indices])
        detail = desc[indices]
        border = edges[indices]
        x = layout_features(
            np.r_[detail.mean(0), np.ptp(detail, axis=0), rect],
            mat,
            np.r_[border.mean(0), np.ptp(border, axis=0)],
        )
        if not np.isfinite(x).all():
            return None
        p = float(predict_head(mat[None], weights, "material")[0])
        q = float(predict_head(x[None], weights, "layout")[0])
        if p < policy["materialMin"] or q < policy["layoutMin"]:
            return None
        votes.append([p, q])
    strong = np.min(votes, axis=0)
    return dict(
        materialScore=round(float(strong[0]), 4),
        layoutScore=round(float(strong[1]), 4),
        peakLineSupport=round(float(alignment), 4),
        facetContrast=round(float(variance), 4),
        captures=len(readers),
        replacedTemplateLines=len(lines),
    )


def revise(graph, readers, roof, g):
    from .roof_segment_model import face_data

    if not eligible(graph, roof, g):
        return graph
    card, weights = registered()
    evidence = supported_plane(
        readers, graph["lines"], rectangularity(roof, g), card["policy"], weights
    )
    if evidence is None:
        return graph
    from .roof_panel_visibility import coverage

    panel_cover = coverage(readers, weights, card["visibility"])
    evidence["panelCoverByCapture"] = [round(v, 3) for v in panel_cover]
    limit = card["visibility"]["obscuredFraction"]
    if panel_cover[0] >= limit:
        # Register the obstruction for review. A previous bare photo cannot establish the
        # current pitch under an array, and the old provisional layout has no support.
        return dict(
            version=VERSION,
            checkpointSha256=card["weightsSha256"],
            source="aerial",
            terraceModel=graph["terraceModel"],
            singlePlaneReview=dict(reason="roof covered by panel-like material", **evidence),
            roofFaces=[],
            lines=[],
            visibleSeams=[],
            apexes=[],
            roofAttachments=[],
            terraceSteps=[],
            terraceReview=[],
            status="Needs review",
            layout="Roof obscured by panels",
            faceAudit=dict(
                status="needs review", openFolds=0, uncertainBoundaries=1, openTerraceSteps=0
            ),
        )
    if any(v >= limit for v in panel_cover[1:]):
        clear = [view for view, c in zip(readers, panel_cover, strict=True) if c < limit]
        evidence = supported_plane(
            clear, graph["lines"], rectangularity(roof, g), card["policy"], weights
        )
        if evidence is None:
            return graph
        evidence["panelCoverByCapture"] = [round(v, 3) for v in panel_cover]
    # Build the replacement from the supplied eave. Old pitched faces, joins and review overlays
    # describe a withdrawn hypothesis and cannot accompany the single inferred face.
    return dict(
        version=VERSION,
        checkpointSha256=card["weightsSha256"],
        source="aerial",
        terraceModel=graph["terraceModel"],
        singlePlaneModel=dict(version=VERSION, weightsSha256=card["weightsSha256"], **evidence),
        roofFaces=[dict(face_data(roof, 0, g), form="single roof surface")],
        lines=[],
        visibleSeams=[],
        apexes=[],
        roofAttachments=[],
        terraceSteps=[],
        terraceReview=[],
        status="Inferred from aerial",
        layout="Single roof surface",
        faceAudit=dict(
            status="single surface", openFolds=0, uncertainBoundaries=0, openTerraceSteps=0
        ),
    )

"""Separate a photographed hipped roof from a dark extension of the map footprint.

All geometry is inferred from the original image and the supplied 2D perimeter.
No survey heights or interior reference folds are used here.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from . import roof_layered_pitches as parent
from . import roof_valley_layouts as layouts
from .intersecting_pitch_valleys import allowed
from .wing_valley_spans import protected

VERSION = "shadow-eaves-v1"
norm = np.linalg.norm


@dataclass
class Frame:
    origin: np.ndarray
    basis: np.ndarray
    length: float
    width: float
    shadow: float

    def world(self, points):
        return self.origin + np.asarray(points) @ self.basis.T


def frames(shape, g):
    """Construct an eave frame only if a real setback brackets the dark end.
    A rectangle, a courtyard or a short notch is insufficient evidence."""
    if not (
        0.035 <= g <= 0.25
        and shape.geom_type == "Polygon"
        and shape.is_valid
        and not shape.interiors
    ):
        return
    ring = np.asarray(orient(shape.simplify(0.10 / g), sign=1).exterior.coords)[:-1] * g
    if not 6 <= len(ring) <= 40:
        return
    sides = np.roll(ring, -1, axis=0) - ring
    lengths = norm(sides, axis=1)
    if lengths.min() < 1.0e-5:
        return
    i = int(lengths.argmax())
    length = lengths[i]
    if not 7.5 <= length <= 55:
        return
    u = sides[i] / length
    v = u[::-1] * [-1, 1]
    heights = (ring - ring[i]) @ v
    # The longest run needs a parallel edge on the other side. Distinct
    # wings can interrupt that edge, so group collinear segments.
    opposite = (sides @ u / lengths < -0.996) & (heights > 4) & (heights < min(24, 0.83 * length))
    if not opposite.any():
        return
    bands = heights[opposite]
    leading = (abs(bands[:, None] - bands) < 0.28) @ lengths[opposite]
    width = bands[leading.argmax()]
    if leading.max() < 0.40 * length:
        return
    for origin, axis in [(ring[i], u), (ring[(i + 1) % len(ring)], -u)]:
        basis = np.stack([axis, v], axis=1)
        r = (ring - origin) @ basis
        depth = -r[:, 0].min()
        if depth < 1.8 or depth > 1.15 * width:
            continue
        local = Polygon(r)
        if local.intersection(box(0, 0, length, width)).area < 0.92 * width * length:
            continue
        # Beyond the end the old outline includes a substantial band, not
        # just a spurious corner or a small architectural step.
        outside = box(-min(depth, 2.5), 0.1 * width, 0, 0.9 * width)
        if local.intersection(outside).area < 0.82 * outside.area:
            continue
        yield Frame(origin, basis, length, width, depth)


def sample(pixels, frame, g, q):
    xy = (frame.world(q) / g).astype("f4")
    return cv2.remap(
        pixels,
        xy.reshape(-1, xy.shape[-2], 2),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(np.nan,) * 3,
    ).reshape(*xy.shape[:-1], 3)


def contrasts(pixels, frame, g, a, b, trim=0.085):
    """Estimate line support down the whole edge. A dark seam between two
    similar surfaces can still be a strong line in the centre strip."""
    t = np.linspace(trim, 1 - trim, 51)
    d = b - a
    n = d[:, ::-1] * [-1, 1] / norm(d, axis=1)[:, None]
    p = a[:, None] + t[None, :, None] * d[:, None]
    spread = max(0.15, 1.35 * g)
    q = p[:, None] + np.array([-1.0, 0.0, 1.0])[None, :, None, None] * spread * n[:, None, None]
    left, mid, right = sample(pixels, frame, g, q).transpose(1, 0, 2, 3)
    jump = abs(left - right).mean(2)
    stroke = abs(mid - 0.5 * (left + right)).mean(2)
    response = np.maximum(jump, 1.6 * stroke)
    valid = np.isfinite(response).all(axis=1)
    response[~valid] = 0
    return response, left, right


def border(pixels, frame, g, at, normal, lo, hi, span):
    """Search across a wall, keeping the two endpoints on one line."""
    normal = np.array(normal)
    other = 1 - normal
    step = max(g / 2, 0.04)
    shifts = np.arange(-span, span + step * 0.25, step)
    a = (at + shifts[:, None]) * normal + lo * other
    b = (at + shifts[:, None]) * normal + hi * other
    power, _, _ = contrasts(pixels, frame, g, a, b)
    share = (power > 12).mean(1)
    fit = np.minimum(power, 32).mean(1) / 32
    score = 0.45 * share + 0.55 * fit - 0.035 * abs(shifts)
    i = score.argmax()
    return float(at + shifts[i]), float(score[i])


def dark_end(pixels, frame, g, x, y0, y1):
    """Darkness alone is never a cut. Test inside, outside and farther away."""
    x = x[:, None]
    y = y0 + np.linspace(0.10, 0.90, 45) * (y1 - y0)
    offsets = np.array([-1.35, -0.64, -0.28, 0.24, 0.58])
    xy = np.stack(np.broadcast_arrays((x + offsets)[..., None], y), axis=-1)
    left, near, rim, right, inside = sample(pixels, frame, g, xy).mean(3).transpose(1, 0, 2)
    dark = (left + near) / 2
    bright = (inside + right) / 2
    return ((bright - dark >= 16) & (dark < 0.79 * bright) & (dark < 88) & (right - rim > 9)).mean(
        1
    )


def hips(pixels, frame, g, ends, y0, y1, sign):
    """Vote for the base of a triangle using both visible diagonals. A single
    parallel shadow or the edge of an awning cannot supply the other arm."""
    half = (y1 - y0) / 2
    factors = np.arange(0.8, 1.151, 0.05)
    starts = np.repeat(ends, len(factors))
    tips = starts + sign * half * np.tile(factors, len(ends))

    def vertical(x, y):
        return np.column_stack([x, np.full_like(x, y)])

    target = vertical(tips, (y0 + y1) / 2)
    responses = []
    for side in [y0, y1]:
        power, _, _ = contrasts(pixels, frame, g, vertical(starts, side), target)
        score = 0.5 * np.minimum(power, 21).mean(1) / 21 + 0.5 * (power > 10).mean(1)
        responses.append(score)
    power, _, _ = contrasts(pixels, frame, g, vertical(ends, y0), vertical(ends, y1))
    edge = 0.5 * np.minimum(power, 32).mean(1) / 32 + 0.5 * (power > 13).mean(1)
    strong, weak = np.maximum(*responses), np.minimum(*responses)
    score = 0.25 * strong + 0.45 * weak + 0.30 * np.repeat(edge, len(factors))
    score -= 0.12 * np.abs(np.tile(factors, len(ends)) - 1)
    i = score.argmax()
    return dict(
        x=float(starts[i]),
        tip=float(tips[i]),
        edge=float(edge[i // len(factors)]),
        strong=float(strong[i]),
        weak=float(weak[i]),
        quality=float(score[i]),
    )


def inspect(pixels, frame, g):
    length = frame.length
    w = frame.width
    lo, a = border(pixels, frame, g, 0, (0, 1), 0, length, 1.35)
    hi, b = border(pixels, frame, g, w, (0, 1), 0, length, 1.35)
    if hi - lo < 0.84 * w or hi - lo > 1.16 * w or min(a, b) < 0.38:
        return
    step = max(0.04, g / 2)
    left = np.arange(-1.25, 1.26, step)
    dark = dark_end(pixels, frame, g, left, lo, hi)
    if dark.max() < 0.64:
        return
    left = left[dark >= 0.64]
    near = hips(pixels, frame, g, left, lo, hi, 1)
    far = hips(
        pixels,
        frame,
        g,
        np.arange(length - min(0.26 * length, 0.43 * w), length + 1.1, step),
        lo,
        hi,
        -1,
    )
    x, z = near["x"], far["x"]
    y = (hi + lo) / 2
    if far["tip"] - near["tip"] < 1.4:
        return
    return dict(
        ring=frame.world([[x, lo], [z, lo], [z, hi], [x, hi]]),
        across=[lo, hi - w],
        ridge=frame.world([[near["tip"], y], [far["tip"], y]]),
        near=near,
        far=far,
        long=[a, b],
        dark=float(dark_end(pixels, frame, g, np.array([x]), lo, hi)[0]),
    )


def supported(fit, shape, g):
    if not fit or min(fit["long"]) < 0.52:
        return False
    if fit["dark"] < 0.72:
        return False
    for end in (fit["near"], fit["far"]):
        if (
            end["edge"] < 0.56
            or end["weak"] < 0.46
            or end["strong"] < 0.65
            or end["quality"] < 0.62
        ):
            return False
    # Allow modest image parallax on the high eaves. Retain the complete
    # input separately. No corrected cadastral polygon is inferred here.
    main = Polygon(fit["ring"] / g)
    return (
        main.is_valid
        and 0.48 <= main.area / shape.area <= 0.95
        and shape.buffer(1.25 / g).covers(main)
        and main.intersection(shape).area > 0.86 * main.area
    )


def detect(photo, shape, g):
    options = list(frames(shape, g))
    if not options:
        return
    pixels = cv2.GaussianBlur(np.asarray(photo.convert("RGB"), dtype="f4"), (3, 3), 0.65)
    valid = [fit for f in options if supported(fit := inspect(pixels, f, g), shape, g)]
    if len(valid) == 1:
        return valid[0]


def eligible(b, shape, g):
    if not allowed(b, shape, g) or b.get("roofForm", {}).get("family") not in ("mixed", "pitched"):
        return False
    if any(
        b.get(k)
        for k in (
            "canopyEave",
            "shadowPlanes",
            "pitchReturns",
            "roofAttachments",
            "jointPitches",
            "sidePitches",
            "planeIntersections",
            "shadowEave",
            "terraceSteps",
            "branchPlanes",
            "geometry_reviewed",
            "humanEdited",
            "checked",
            "locked",
        )
    ):
        return False
    eave = b.get("eaveKeypoints") or {}
    if eave.get("applied") or eave.get("locked"):
        return False
    # This route may supersede a weak template, never a reviewed fold or
    # a measured face. Keep the full parent graph when ownership is unclear.
    labels = [eave] + [
        q for key in ("lines", "apexes", "visibleSeams", "roofFaces") for q in b.get(key, [])
    ]
    if any(
        protected(q)
        or q.get("source") == "manual"
        or q.get("checked")
        or q.get("humanEdited")
        or q.get("locked")
        for q in labels
    ):
        return False
    if any(v.get("source") != "pitched layout for review" for v in b.get("lines", [])):
        return False
    return not any(not q.get("reviewOnly") for q in b.get("visibleSeams", []))


def anchor(graph, fit, g):
    """Map a raised roof back to its footprint without moving any photo pixels.

    Opposite eaves estimate across-roof displacement independently. An existing
    aligned crest junction constrains the along-roof component. Require agreement
    before shifting the entire graph, including its faces, by one vector.
    """
    if "across" not in fit:
        return
    offsets = np.asarray(fit["across"])
    if np.ptp(offsets) > 0.55 or max(abs(offsets)) > 1.35:
        return
    axis = fit["ridge"][1] - fit["ridge"][0]
    span = norm(axis)
    u = axis / span
    v = fit["ring"][3] - fit["ring"][0]
    v = v / norm(v)
    edges = [
        (line["kind"], np.array(line["points"]) * g)
        for line in graph.get("lines", [])
        if len(line["points"]) == 2
    ]
    votes = []
    for kind, path in edges:
        if kind != "ridge":
            continue
        length = norm(path[1] - path[0])
        if length < max(2.5, span * 0.55) or abs((path[1] - path[0]) @ u) < 0.996 * length:
            continue
        if (path[1] - path[0]) @ u < 0:
            path = path[::-1]
        for corner, tip in zip(path, fit["ridge"], strict=True):
            d = tip - corner
            if norm(d) > 1.65 or max(abs(offsets - d @ v)) > 0.38:
                continue
            # An interior junction is usable only with a second non-parallel
            # incident fold. A nearby free endpoint must not pull the outline.
            if any(
                norm(q[1] - q[0]) > 0.85
                and norm(q - corner, axis=1).min() < 0.05
                and abs((q[1] - q[0]) @ v) > 0.28 * norm(q[1] - q[0])
                for _, q in edges
            ):
                votes.append(float(d @ u))
    if not votes or np.ptp(votes) > 0.5:
        return
    shift = np.mean(votes) * u + offsets.mean() * v
    if not 0.14 <= norm(shift) <= 1.65:
        return
    return dict(
        offset=(shift / g).tolist(),
        metres=shift.tolist(),
        method="opposing eaves and crest",
        eaveOffsetsM=offsets.tolist(),
        junctions=len(votes),
    )


def draw(graph, shape, g, fit):
    """Build every fold and closed face on the same four photographed corners."""
    aligned = anchor(graph, fit, g)
    if aligned:
        delta = np.asarray(aligned["metres"])
        fit = {**fit, "ring": fit["ring"] - delta, "ridge": fit["ridge"] - delta}
        if not supported(fit, shape, g):
            return graph
    main = Polygon(fit["ring"] / g)
    ring = np.asarray(main.exterior.coords)[:-1]
    a, b, c, d = fit["ring"]
    p, q = fit["ridge"]
    left, right = [fit[k]["quality"] for k in ("near", "far")]
    folds = [
        ("hip", [a, p], left),
        ("hip", [d, p], left),
        ("hip", [b, q], right),
        ("hip", [c, q], right),
        ("ridge", [p, q], min(left, right)),
    ]
    cells = [[a, b, q, p], [b, c, q], [c, d, p, q], [d, a, p]]
    # Avoid leaking stale line references or face IDs into the main roof.
    kept = {
        k: graph[k]
        for k in ("version", "source", "checkpointSha256", "roofForm", "lines")
        if k in graph
    }
    h = layouts.rebuild(
        kept, main, g, cells, folds, [(p, left), (q, right)], "Photographed hip ends"
    )
    if not h or any(len(v.get("faces", [])) != 2 for v in h["lines"]):
        return graph
    if aligned:
        h["planeIntersections"] = dict(alignment=aligned)
    h.update(status="partial_trace", layout="Main hipped roof only")
    h["faceAudit"].update(status="needs review", uncertainBoundaries=1)
    raw = np.asarray(shape.exterior.coords)[:-1]
    h["shadowEave"] = dict(
        version=VERSION,
        reviewOnly=True,
        scope="upper pitched roof",
        priorRing=raw.tolist(),
        priorM2=round(shape.area * g * g, 2),
        mainM2=round(main.area * g * g, 2),
        edgeSupport=[*fit["long"], fit["near"]["edge"], fit["far"]["edge"]],
        darkSamples=round(fit["dark"] * 45),
        samples=45,
        hipSupport=[[fit[k]["weak"], fit[k]["strong"]] for k in ["near", "far"]],
        note="Check the adjoining surfaces separately. The original building extent is retained.",
    )
    h["eaveKeypoints"] = dict(
        version=VERSION,
        applied=True,
        ring=ring.tolist(),
        holes=[],
        moved=[],
        corners=[
            dict(
                vertex=i,
                point=z.tolist(),
                original=raw[norm(raw - z, axis=1).argmin()].tolist(),
                kind="outside",
                status="shadow-correction",
            )
            for i, z in enumerate(ring)
        ],
    )
    return h


def apply(graph, photo, shape, g):
    if not eligible(graph, shape, g):
        return graph
    fit = detect(photo, shape, g)
    return draw(graph, shape, g, fit) if fit else graph


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "shadow-eaves"
    prior = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="layered-pitches" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return prior
    return apply(prior, photo, roof, g)

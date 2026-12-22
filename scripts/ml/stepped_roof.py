"""Image-only scoring of eave returns and raised roof steps at visible seams."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import small_roof_elbows as prior

VERSION = "stepped-eaves-v2"
WEIGHTS = Path(__file__).with_name("data") / "fold-model" / (VERSION + ".npz")


@lru_cache(maxsize=1)
def heads():
    raw = WEIGHTS.read_bytes()
    card = json.loads(WEIGHTS.with_suffix(".json").read_bytes())
    if card["version"] != VERSION or card["weightsSha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Stepped roof weights differ from their model card")
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        return {
            name: {k[len(name) + 1 :]: arrays[k] for k in arrays if k.startswith(name + "_")}
            for name in ("boundary", "step", "valley", "corner")
        }


def observation(image, roof, g):
    im = np.asarray(image.convert("RGB"))
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(roof.exterior.coords) - 0.5).astype(np.int32)], 1)
    for h in roof.interiors:
        cv2.fillPoly(mask, [np.rint(np.asarray(h.coords) - 0.5).astype(np.int32)], 0)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    pixels = lab[inside > max(1, 1.4 / g)]
    if not len(pixels):
        pixels = lab[mask > 0]
    if not len(pixels):
        raise ValueError("No roof pixels in crop")
    return dict(
        lab=cv2.GaussianBlur(lab, (0, 0), max(0.62, 0.10 / g)),
        g=g,
        palette=np.quantile(pixels, [0.20, 0.50, 0.80], axis=0).astype(np.float32),
    )


def sample(lab, points):
    pts = (np.asarray(points, np.float32) - 0.5).reshape(-1, 1, 2)
    # cv2.remap has a signed 16-bit dimension limit.
    return np.concatenate(
        [
            cv2.remap(lab, chunk, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
            for chunk in np.array_split(pts, max(1, (len(pts) + 29999) // 30000))
        ]
    ).reshape(*points.shape[:-1], 3)


def boundary_features(obs, xy, inward):
    offsets = np.array([-1.25, -0.66, -0.30, -0.12, 0.12, 0.30, 0.66, 1.25], np.float32)
    band = sample(
        obs["lab"], xy[:, None, :] + inward[:, None, :] * offsets[None, :, None] / obs["g"]
    )
    pal = obs["palette"]
    columns = [band[:, 4], band[:, 1] - band[:, 6]]
    for a, b in ((3, 4), (2, 5), (1, 6), (0, 7), (1, 3), (4, 6), (5, 7)):
        d = band[:, b] - band[:, a]
        columns.extend([d, np.linalg.norm(d, axis=1)[:, None]])
    for side in (1, 5, 7):
        columns.append(np.linalg.norm(band[:, side, None] - pal[None], axis=2))
    return np.column_stack(columns).astype(np.float32)


def seam_features(obs, lines):
    """Contrast across and along the line in metres, invariant to endpoint order."""
    p = np.asarray(lines, float)
    delta = p[:, 1] - p[:, 0]
    length = np.linalg.norm(delta, axis=1).clip(0.001)
    n = delta[:, ::-1] * [-1, 1] / length[:, None]
    ctr = p[:, :1] + np.linspace(0.15, 0.85, 13)[None, :, None] * delta[:, None]
    off = np.array([-1.25, -0.8, -0.48, -0.25, -0.11, 0, 0.11, 0.25, 0.48, 0.8, 1.25])
    band = sample(
        obs["lab"], ctr[:, :, None] + n[:, None, None] * off[None, None, :, None] / obs["g"]
    )
    # Photographic shadows can occur on either side. Orient toward the brighter flank.
    flip = band[:, :, :3, 0].mean(axis=(1, 2)) > band[:, :, -3:, 0].mean(axis=(1, 2))
    band[flip] = band[flip, :, ::-1, :]
    columns = [np.minimum(18, length * obs["g"])[:, None]]
    median = np.median(band, axis=1)
    for a, b in (
        (0, 10),
        (1, 9),
        (2, 8),
        (3, 7),
        (4, 6),
        (0, 3),
        (1, 4),
        (3, 5),
        (5, 7),
        (6, 9),
        (7, 10),
    ):
        d = band[:, :, b] - band[:, :, a]
        columns.extend(
            [
                np.median(d, axis=1),
                np.quantile(np.linalg.norm(d, axis=2), 0.25, axis=1)[:, None],
                (d[:, :, 0] > 0).mean(axis=1)[:, None],
            ]
        )
    crest = median[:, :, 0] - ((median[:, 0, 0] + median[:, -1, 0]) / 2)[:, None]
    columns.extend(
        [
            crest[:, 2:9],
            np.quantile(band[:, :, [1, 5, 9], 0], 0.8, axis=1)
            - np.quantile(band[:, :, [1, 5, 9], 0], 0.2, axis=1),
        ]
    )
    return np.column_stack(columns).astype(np.float32)


def chains(ring, g):
    """Monotone eave runs may include short transverse connectors or a clipped corner."""
    edges = np.roll(ring, -1, axis=0) - ring
    out = []
    for axis in np.eye(2):
        for sign in (-1, 1):
            u = axis * sign
            ds = edges @ u * g
            dv = np.abs(edges @ (u[::-1] * [-1, 1])) * g
            major = (ds > 0.28) & (dv <= 0.85 * ds + 0.65)
            allowed = major | ((ds > -0.10) & (dv < 3.25))
            if allowed.all():
                continue
            for i in np.flatnonzero(allowed & ~np.roll(allowed, 1)):
                seq = []
                while allowed[(i + len(seq)) % len(ring)]:
                    seq.append((i + len(seq)) % len(ring))
                while seq and not major[seq[0]]:
                    seq.pop(0)
                while seq and not major[seq[-1]]:
                    seq.pop()
                if seq and ds[seq].sum() >= 2.2 and (np.abs(ds[seq]) < 75).all():
                    out.append((seq, u))
    return out


def decode(obs, ring, indices, u, axes, options):
    sign = 1 if Polygon(ring).exterior.is_ccw else -1
    v = u[::-1] * [-1, 1] * sign
    g = obs["g"]
    segment = ring[[*indices, (indices[-1] + 1) % len(ring)]]
    a, b = segment @ u * g, segment @ v * g
    if a[-1] - a[0] < 2.2 or a[-1] - a[0] > 68 or np.ptp(b) > 17:
        return None
    # Use a sub-metre station grid. A run is a sequence of straight ledges joined
    # by explicit perpendicular crossarms, including recesses absent from the seed.
    step = 0.19
    count = max(6, round((a[-1] - a[0]) / step))
    xs = a[0] + (np.arange(count) + 0.5) / count * (a[-1] - a[0])
    ys = (
        np.arange(
            np.floor((b.min() - options["radius"] - 0.13) / 0.13),
            np.ceil((b.max() + options["radius"] + 0.13) / 0.13) + 1,
        )
        * 0.13
    )
    seed = np.interp(xs, np.maximum.accumulate(a), b)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    aligned = (X[:, :, None] * u + Y[:, :, None] * v) / g
    xy = (aligned @ axes.T + obs.get("origin", 0)).reshape(-1, 2)
    normals = np.broadcast_to(v @ axes.T, (len(xy), 2))
    observations = [obs, *obs.get("views", [])]
    fields = []
    for view in observations:
        design = boundary_features(view, xy, normals)
        evidence = prior.probabilities(design, heads()["boundary"]).reshape(X.shape)
        score = np.log(np.clip(evidence, 0.012, 0.995) / np.clip(1 - evidence, 0.005, 0.99))
        colour = sample(view["lab"], xy).reshape(*X.shape, 3)
        p20, median, p80 = view["palette"]
        spread = np.maximum((p80 - p20) * 0.70, [9.0, 2.8, 2.8])
        distance = np.sqrt(np.sum(((colour - median) / spread) ** 2, axis=2))
        membership = np.clip(1.65 - distance, -2.0, 1.0)
        # An eave separates a contiguous inward roof from its surroundings. A
        # second border beyond a dark gap can have a very strong local gradient.
        area = -0.13 * np.cumsum(membership, axis=1)
        fields.append(np.clip(score, -2.4, 2.8) + options["material"] * area)
    score = np.mean(fields, axis=0)
    gap = np.abs(Y - seed[:, None])
    utility = score - options["distance"] * gap
    utility[gap > options["radius"]] = -35
    scaled = options["change"]
    dif = np.abs(ys[:, None] - ys[None, :])
    costs = np.where(dif < 0.01, 0, scaled + options["jump"] * dif)
    costs[(dif > 0.01) & (dif < 0.39 - 1e-6)] = 1e4
    costs[dif > 3.4] = 1e4
    prev = utility[0] - np.abs(ys - b[0]) * options["anchor"]
    back = np.empty((count, len(ys)), np.int16)
    for k in range(1, count):
        mat = prev[:, None] - costs
        back[k] = mat.argmax(axis=0)
        prev = utility[k] + np.max(mat, axis=0)
    path = np.empty(count, int)
    path[-1] = np.argmax(prev - options["anchor"] * np.abs(ys - b[-1]))
    for k in range(count - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    cuts = np.r_[0, np.flatnonzero(np.diff(path)) + 1, count]
    route = [[a[0], b[0]]]
    for i, j in zip(cuts[:-1], cuts[1:], strict=True):
        left = a[0] + i / count * (a[-1] - a[0])
        right = a[0] + j / count * (a[-1] - a[0])
        if (right - left) < options["minRun"]:
            return None
        y = ys[path[i]]
        route.extend([[left, y], [right, y]])
    route.append([a[-1], b[-1]])
    route = np.asarray(route)
    # If a long neighbouring side can be continued, slide the endpoint along it.
    # This prevents a narrow double bend at the join; other neighbours keep their endpoint.
    prevseg = ring[indices[0]] - ring[(indices[0] - 1) % len(ring)]
    nextseg = ring[(indices[-1] + 2) % len(ring)] - ring[(indices[-1] + 1) % len(ring)]
    for end, adj in ((0, prevseg), (-1, nextseg)):
        if (
            abs(adj @ u) < 0.22 * max(0.01, abs(adj @ v))
            or abs(route[end, 1] - route[1 if end == 0 else -2, 1]) < 0.21
        ):
            route[end] = route[1 if end == 0 else -2]
    route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 0.04]]
    if len(route) < 2:
        return None
    chosen = score[np.arange(count), path]
    old = score[np.arange(count), np.argmin(gap, axis=1)]
    gain = float(np.mean(chosen - old))
    mean_shift = np.mean(np.abs(ys[path] - seed))
    if gain < options["gain"] or mean_shift < 0.15:
        return None
    points = (route[:, :1] * u + route[:, 1:] * v) / g
    return points, gain, float(mean_shift)


DEFAULTS = dict(
    change=5.4,
    jump=1.85,
    distance=0.43,
    radius=3.6,
    anchor=2.1,
    minRun=0.52,
    gain=0.55,
    material=0.7,
)


def refit(image, seed, g, options=None, *, views=()):
    """Apply corroborated monotone runs to the incumbent outline, keeping its holes."""
    options = DEFAULTS if options is None else options
    ring = np.asarray(seed.exterior.coords[:-1], float)
    axes, coherence = prior._axes(ring)
    if coherence < 0.58 or g <= 0 or not 18 < seed.area * g * g < 3000:
        return seed, 0
    obs = observation(image, seed, g)
    obs["views"] = [observation(im, seed, g) for im in views]
    obs["origin"] = ring.mean(axis=0)
    aligned = (ring - obs["origin"]) @ axes
    proposals = []
    for seq, u in chains(aligned, g):
        prop = decode(obs, aligned, seq, u, axes, options)
        if prop is not None:
            line, gain, shift = prop
            proposals.append((gain, seq, line @ axes.T + obs["origin"]))
    if not proposals:
        return seed, 0
    used = set()
    replacements = {}
    removed = set()
    final = seed
    for _, seq, path in sorted(proposals, key=lambda p: p[0], reverse=True):
        indices = [*seq, (seq[-1] + 1) % len(ring)]
        if used.intersection(indices):
            continue
        trial = {**replacements, indices[0]: path}
        skip = removed | set(indices[1:])
        pts = np.concatenate([trial.get(k, p[None]) for k, p in enumerate(ring) if k not in skip])
        poly = Polygon(pts, seed.interiors)
        if (
            poly.is_valid
            and poly.area > 0
            and poly.symmetric_difference(seed).area / seed.area < 0.18
            and poly.boundary.hausdorff_distance(seed.boundary) * g < 3.45
        ):
            final = poly
            used.update(indices)
            replacements, removed = trial, skip
    return final, len(replacements)


def seam_scores(image, roof, g, lines, *, views=()):
    """Score matching source-pixel paths on all registered images, at their finest real scale."""
    if not len(lines):
        return np.empty((0, 2))
    if max(image.size) > 650:
        from shapely.affinity import translate

        x, y, X, Y = roof.bounds
        x, y = max(0, int(np.floor(x - 3 / g))), max(0, int(np.floor(y - 3 / g)))
        X, Y = min(image.width, int(np.ceil(X + 3 / g))), min(image.height, int(np.ceil(Y + 3 / g)))
        return seam_scores(
            image.crop((x, y, X, Y)),
            translate(roof, -x, -y),
            g,
            np.asarray(lines) - [x, y],
            views=[v.crop((x, y, X, Y)) for v in views],
        )
    results = []
    for im in (image, *views):
        feats = seam_features(observation(im, roof, g), lines)
        results.append(
            np.column_stack([prior.probabilities(feats, heads()[k]) for k in ("step", "valley")])
        )
    return np.mean(results, axis=0)


def valley_candidates(graph):
    return [
        line for line in graph["lines"] if line["kind"] == "valley" and len(line["points"]) == 2
    ]


def inspect_seams(graph, g, scores):
    """Score each arm independently and retain ambiguous crease geometry for the reviewer."""
    previous = prior.review_bent_valleys(graph, g)
    warnings = {
        line["id"]
        for line in previous.get("visibleSeams", [])
        if line.get("reviewReason", "").startswith("Two arms")
    }
    candidates = valley_candidates(graph)
    if not candidates:
        return previous
    step, valley = np.asarray(scores).T
    card = json.loads(WEIGHTS.with_suffix(".json").read_bytes())
    reviews = {}
    restored = set()
    for line, s, v in zip(candidates, step, valley, strict=True):
        reason = None
        raised = s >= card["stepThreshold"] and v <= card["maxValley"]
        if raised:
            reason = "The aerial profile resembles a surveyed height step. Verify the level change."
        elif v <= card.get("uncertainValley", 0) and s >= card.get("uncertainStep", 1):
            reason = "This seam has weak evidence of two draining slopes and needs its roof level checked."
        elif line["id"] in warnings:
            if v >= card["restoreValley"] and s <= card["restoreMaxStep"]:
                restored.add(line["id"])
            else:
                reason = "The shared faces bend here and the imagery leaves the drainage direction unresolved."
        if reason:
            reviews[line["id"]] = {
                **line,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewReason": reason,
                "stepScore": round(float(s), 4),
                "valleyScore": round(float(v), 4),
                "stepAssessment": "likely height step" if raised else "uncertain seam",
            }
    if not reviews and not restored:
        return graph
    audit = dict(graph.get("faceAudit", {}))
    if reviews:
        audit.update(
            status="needs review",
            uncertainBoundaries=audit.get("uncertainBoundaries", 0) + len(reviews),
        )
    return {
        **graph,
        "lines": [line for line in graph["lines"] if line["id"] not in reviews],
        "visibleSeams": [*graph.get("visibleSeams", []), *reviews.values()],
        "faceAudit": audit,
        "stepReview": {
            "suspectedSteps": [
                i for i, r in reviews.items() if r["stepAssessment"] == "likely height step"
            ],
            "unresolved": [
                i for i, r in reviews.items() if r["stepAssessment"] == "uncertain seam"
            ],
            "retainedBentArms": sorted(restored),
        },
    }


def corner_routes(image, seed, g, *, views=()):
    """Rank short right-angle completions, including three-arm returns between parallel eaves."""
    ring = np.asarray(seed.exterior.coords[:-1])
    axes, coherence = prior._axes(ring)
    if coherence < 0.60 or len(ring) < 4:
        return []
    aligned = (ring - ring[0]) @ axes * g
    edges = np.roll(aligned, -1, axis=0) - aligned
    orientation = 1 if seed.exterior.is_ccw else -1
    candidates = []
    notch_axes = []
    paths = []
    stats = []
    for i, d in enumerate(edges):
        lengths = abs(d)
        if (
            min(lengths) < 0.39
            or min(lengths) > 3.75
            or max(lengths) > 34.0
            or min(lengths) < 0.012 * max(lengths)
        ):
            continue
        a, b = aligned[i], aligned[(i + 1) % len(ring)]
        before, after = edges[(i - 1) % len(ring)], edges[(i + 1) % len(ring)]
        for axis in (0, 1):
            across = 1 - axis
            elbow = a.copy()
            elbow[axis] = b[axis]
            options = [[a, elbow, b]]
            if lengths[axis] > 1.30 and lengths[across] >= 0.42:
                for t in np.linspace(
                    0.42 / lengths[axis],
                    1 - 0.42 / lengths[axis],
                    min(71, max(3, round(lengths[axis] / 0.38))),
                ):
                    one, two = a.copy(), b.copy()
                    one[axis] = two[axis] = a[axis] + t * d[axis]
                    options.append([a, one, two, b])
            for option in options:
                p = np.asarray(option)
                arms = np.diff(p, axis=0)
                norms = np.linalg.norm(arms, axis=1)
                unit = arms / norms[:, None]
                incoming = before / max(np.linalg.norm(before), 0.001)
                outgoing = after / max(np.linalg.norm(after), 0.001)
                c0 = incoming @ unit[0]
                c1 = outgoing @ unit[-1]
                if min(c0, c1) < -0.43:
                    continue
                path = np.vstack([aligned[(i - 1) % len(ring)], p, aligned[(i + 2) % len(ring)]])
                vec = np.diff(path, axis=0)
                short = np.minimum(
                    np.linalg.norm(vec[:-1], axis=1), np.linalg.norm(vec[1:], axis=1)
                )
                cross = (vec[:-1, 0] * vec[1:, 1] - vec[:-1, 1] * vec[1:, 0]) * orientation
                turns = np.arctan2(cross, np.sum(vec[:-1] * vec[1:], axis=1))
                inward = (
                    (turns < -np.deg2rad(52))
                    & (turns > -np.deg2rad(132))
                    & (short >= 0.42)
                    & (short <= 3.5)
                )
                if not inward.any():
                    continue
                lifted = p / g @ axes.T + ring[0]
                notch = lifted[inward]
                # Ignore corners already explained by the original incoming/outgoing turns.
                orig = np.stack((before, d, after))
                cr = (orig[:-1, 0] * orig[1:, 1] - orig[:-1, 1] * orig[1:, 0]) * orientation
                rot = np.arctan2(cr, np.sum(orig[:-1] * orig[1:], axis=1))
                oldlen = np.linalg.norm(orig, axis=1)
                oldside = np.minimum(oldlen[:-1], oldlen[1:])
                existing = lifted[[0, -1]][
                    (rot < -np.deg2rad(50))
                    & (rot > -np.deg2rad(135))
                    & (oldside >= 0.42)
                    & (oldside <= 3.5)
                ]
                if len(existing):
                    notch = notch[
                        (np.linalg.norm(notch[:, None] - existing[None], axis=2) * g > 0.75).all(
                            axis=1
                        )
                    ]
                if len(notch) != 1:
                    continue
                rows = np.stack(
                    [
                        np.vstack([lifted[0], lifted[-1]]),
                        *[lifted[j : j + 2] for j in range(len(lifted) - 1)],
                    ]
                )
                j = int(np.argmin(np.linalg.norm(lifted - notch[0], axis=1)))
                dirs = vec[j : j + 2] / np.linalg.norm(vec[j : j + 2], axis=1)[:, None]
                inward_normal = dirs[:, ::-1] * [-1, 1] * orientation
                notch_axes.append(inward_normal @ axes.T)
                candidates.append((i, lifted[1:-1], notch[0]))
                paths.append(rows)
                stats.append(
                    [
                        len(arms),
                        coherence,
                        min(lengths),
                        max(lengths),
                        min(norms),
                        max(norms),
                        min(c0, c1),
                        max(c0, c1),
                        min(abs(incoming).max(), abs(outgoing).max()),
                        abs(incoming @ outgoing),
                        min(np.linalg.norm(before), np.linalg.norm(after)),
                        max(np.linalg.norm(before), np.linalg.norm(after)),
                        min(
                            np.linalg.norm(notch[0] - lifted[0]),
                            np.linalg.norm(notch[0] - lifted[-1]),
                        )
                        * g,
                        max(
                            np.linalg.norm(notch[0] - lifted[0]),
                            np.linalg.norm(notch[0] - lifted[-1]),
                        )
                        * g,
                    ]
                )
    if not paths:
        return []
    links = np.concatenate(paths)
    delta = links[:, 1] - links[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    n = delta[:, ::-1] * [-1, 1] * orientation / lengths[:, None]
    stations = links[:, :1] + np.linspace(0.14, 0.86, 7)[None, :, None] * delta[:, None]
    features = []
    corners = []
    normals = np.array(notch_axes)
    location = np.array([r[2] for r in candidates])
    for im in (image, *views):
        obs = observation(im, seed, g)
        x = boundary_features(
            obs,
            stations.reshape(-1, 2),
            np.broadcast_to(n[:, None, :], stations.shape).reshape(-1, 2),
        )
        probs = prior.probabilities(x, heads()["boundary"]).reshape(stations.shape[:2])
        q = np.concatenate(
            [
                prior._edge_evidence(obs["lab"], part[:, 0], part[:, 1], g)
                for part in np.array_split(links, max(1, (len(links) + 4095) // 4096))
            ]
        )
        features.append(np.column_stack((q, probs.mean(axis=1), np.quantile(probs, 0.25, axis=1))))
        quadrant = []
        for arm in (0.22, 0.44, 0.72):
            quad = np.array(
                [
                    sample(obs["lab"], location + (a * normals[:, 0] + b * normals[:, 1]) * arm / g)
                    for a, b in ((-1, -1), (1, -1), (-1, 1), (1, 1))
                ]
            )
            # The concave eave has three roof quadrants and one outdoor quadrant.
            between = np.linalg.norm(quad[1:] - quad[0], axis=-1)
            within = np.linalg.norm(quad[[1, 2, 3]] - quad[[2, 3, 1]], axis=-1)
            quadrant.extend(
                [
                    between.min(axis=0),
                    between.mean(axis=0),
                    within.mean(axis=0),
                    between.min(axis=0) - within.mean(axis=0),
                ]
            )
            center = obs["palette"][1]
            quadrant.extend(
                [
                    np.linalg.norm(quad[0] - center, axis=1),
                    np.linalg.norm(quad[1:] - center, axis=2).mean(axis=0),
                ]
            )
        corners.append(np.column_stack(quadrant))
    scores = np.mean(features, axis=0)
    corner_evidence = np.mean(corners, axis=0)
    begin = 0
    output = []
    for route, stat, p, lshape in zip(candidates, stats, paths, corner_evidence, strict=True):
        group = scores[begin : begin + len(p)]
        base = group[0]
        v = group[1:]
        sig = np.r_[
            stat,
            base,
            v.min(axis=0),
            v.mean(axis=0),
            v.max(axis=0),
            v.mean(axis=0) - base,
            v.min(axis=0) - base,
            lshape,
        ]
        output.append((*route, sig))
        begin += len(p)
    return output


def local_returns(image, seed, g, views):
    routes = corner_routes(image, seed, g, views=views)
    if not routes:
        return seed, 0
    ranking = prior.probabilities(np.array([q[3] for q in routes]), heads()["corner"])
    card = json.loads(WEIGHTS.with_suffix(".json").read_bytes())
    threshold = card["cornerThreshold"]
    ring = np.asarray(seed.exterior.coords[:-1])
    previous = prior.small_corners(seed, g)
    replacements = {}
    final = seed
    for k in np.argsort(-ranking, kind="stable"):
        if ranking[k] < threshold:
            break
        i, points, notch, _ = routes[k]
        if i in replacements:
            continue
        trial = {**replacements, i: points}
        xy = [p for j, v in enumerate(ring) for p in (v, *trial.get(j, ()))]
        poly = Polygon(xy, seed.interiors)
        if not poly.is_valid or poly.symmetric_difference(seed).area / seed.area > 0.12:
            continue
        now = prior.small_corners(poly, g)
        if not len(now) or (np.linalg.norm(now - notch, axis=1) * g).min() > 0.30:
            continue
        if len(previous) and np.any(
            (np.linalg.norm(previous[:, None] - now[None], axis=2) * g).min(axis=1) > 0.55
        ):
            continue
        if len(now) > len(previous) + 1:
            continue
        previous, replacements, final = now, trial, poly
    return final, len(replacements)


def refine(image, seed, g, *, views=(), prior_method=None):
    """Use local returns on simple seeds. Reconsider a jagged learned silhouette across dates."""
    if views and prior_method == "learned eave":
        broad, count = refit(image, seed, g, views=views)
        if (
            count
            and len(broad.exterior.coords) < len(seed.exterior.coords)
            and len(prior.small_corners(broad, g)) <= len(prior.small_corners(seed, g))
        ):
            return broad, dict(method="paired eave", returns=count)
    p, count = local_returns(image, seed, g, views)
    return p, dict(method="learned local returns" if count else "previous eave", returns=count)

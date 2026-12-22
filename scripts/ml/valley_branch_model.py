"""Apply the trained branch detector to native pixels, the training scale and registered finer imagery."""

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import LineString

from . import fold_retrace as base
from . import valley_branches as branch


def views(photo, roof, gsd, detail=None):
    yield photo, roof, gsd, np.ones(2), np.zeros(2), "native"
    if 0.04 <= gsd < 0.19:
        pad = int(round(3.8 / gsd))
        lo = np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - pad)
        hi = np.minimum(photo.size, np.ceil(roof.bounds[2:]).astype(int) + pad)
        span = hi - lo
        size = np.maximum(1, np.rint(span * gsd / 0.2359375).astype(int))
        k = size / span
        offset = (0.5 - lo) * k - 0.5
        chip = photo.crop((*lo, *hi)).resize(tuple(size), Image.Resampling.LANCZOS)
        yield (
            chip,
            affine_transform(roof, [k[0], 0, 0, k[1], *offset]),
            gsd / np.sqrt(k.prod()),
            k,
            offset,
            "training scale",
        )
    if detail and detail[2] > 1:
        chip, origin, factor, _ = detail
        k = np.array([factor, factor])
        offset = (0.5 - origin) * k - 0.5
        yield (
            chip,
            affine_transform(roof, [factor, 0, 0, factor, *offset]),
            gsd / factor,
            k,
            offset,
            "registered detail",
        )


def measure(photo, roof, gsd, detail=None):
    p, _ = branch.checkpoint()
    lines, scores, sources, structure = [], [], [], []
    for view, poly, res, scale, offset, source in views(photo, roof, gsd, detail):
        pts, x, labels = branch.generate(view, poly, res)
        if len(pts):
            lines.extend((pts - offset) / scale)
            scores.extend(branch.probabilities(x, p))
            structure.extend(branch.structural_evidence(x) & (0.19 <= res <= 0.32))
            sources.extend(source + " / " + branch.SOURCES[i] for i in labels)
    return (
        np.array(lines).reshape(-1, 2, 2),
        np.asarray(scores),
        sources,
        np.asarray(structure, bool),
    )


def joins_graph(line, rows, roof, gsd):
    candidate = LineString(line)
    if not roof.buffer(0.002).covers(candidate):
        return False
    for row in rows:
        path = LineString(row["points"])
        hit = candidate.intersection(path)
        if hit.is_empty:
            continue
        if (
            hit.geom_type != "Point"
            or max(hit.distance(path.boundary), hit.distance(candidate.boundary)) * gsd > 0.0004
        ):
            return False
    return not base._redundant(line, [np.asarray(r["points"]) for r in rows], gsd)


def apply(trace, points, scores, sources, structure, roof, gsd):
    params, _ = branch.checkpoint()
    _, review = params["thresholds"]
    policy, _ = branch.selection_policy()
    typed = list(trace["lines"])
    seams = list(trace["visibleSeams"])
    existing = [r["points"] for r in typed if r.get("kind") == "valley"]
    existing_reviews = [r["points"] for r in seams if r.get("possibleKind") == "valley"]
    tier = np.flatnonzero(structure)
    automatic = tier[
        branch.select(
            points[tier],
            scores[tier],
            gsd,
            existing=existing,
            minimum=policy["automatic"],
            limit=policy["maximumAutomaticPerRoof"],
        )
    ].tolist()
    candidates = branch.select(points, scores, gsd, existing=existing, minimum=review, limit=4)
    chosen = list(dict.fromkeys(automatic + candidates))
    added = []
    for i in chosen:
        xy = points[i].round(3)
        row = {
            "id": f"branch-{i}",
            "points": xy.tolist(),
            "source": "surveyedBranch",
            "measurement": sources[i],
            "score": round(float(scores[i]), 5),
        }
        if i in automatic and joins_graph(xy, typed, roof, gsd):
            typed.append({**row, "kind": "valley"})
            added.append(xy)
        elif i in candidates and not base._redundant(xy, existing_reviews, gsd):
            seams.append({**row, "possibleKind": "valley"})
            existing_reviews.append(xy)
    if added:
        seams = [r for r in seams if not base._redundant(np.asarray(r["points"]), added, gsd)]
    return {
        **trace,
        "lines": typed,
        "visibleSeams": seams,
        "branchCandidateCount": len(points),
        "status": "partial_trace" if typed else trace["status"],
    }


def refine(trace, photo, roof, gsd, detail=None):
    if trace["status"] == "outside_training_range":
        return trace
    points, scores, sources, structure = measure(photo, roof, gsd, detail)
    return refine_measured(trace, points, scores, sources, structure, photo, roof, gsd, detail)


def partner_candidates(points, scores, seeds, trace, photo, roof, gsd, detail=None):
    """Rank the second measured arm of a return. A companion is an inspection suggestion only."""
    if not seeds or not len(points):
        return []
    from shapely import distance
    from shapely import points as as_points

    # Use the best registered native image for comparing seam appearance on the two arms.
    view, origin, factor = detail[:3] if detail else (photo, np.zeros(2), 1.0)
    extent = np.array(roof.bounds).reshape(2, 2)
    offset = (0.5 - origin) * factor - 0.5
    low = np.maximum(0, np.floor(extent[0] * factor + offset - 3 * factor / gsd).astype(int))
    high = np.minimum(
        view.size, np.ceil(extent[1] * factor + offset + 3 * factor / gsd).astype(int)
    )
    gray = np.asarray(view.crop((*low, *high)).convert("L"), np.float32)
    lengths, axes, normals = base._directions(points)
    seedlines = np.asarray([s["points"] for s in seeds], float)

    def appearance(lines):
        _, _, norm = base._directions(lines)
        stations = lines[:, :1] + np.linspace(0.12, 0.88, 11)[None, :, None] * (
            lines[:, 1:] - lines[:, :1]
        )
        w = np.array([-0.95, -0.48, -0.22, 0, 0.22, 0.48, 0.95])
        at = (
            (stations[:, :, None] + norm[:, None, None] * w[None, None, :, None] / gsd) * factor
            + offset
            - low
        )
        at = at.reshape(len(lines), -1, 2).astype(np.float32)
        import cv2

        samples = cv2.remap(
            gray, at[:, :, 0], at[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).reshape(len(lines), 11, -1)
        a, b = samples[:, :, :3][:, :, ::-1], samples[:, :, 4:]
        mid = samples[:, :, 3:4]
        broad = abs(b - a)
        stripe = mid - (a + b) * 0.5
        edge = np.maximum(broad[:, :, 1], 2 * abs(stripe[:, :, 1]))
        strength = np.minimum(1, np.sqrt(edge.mean(axis=1) * np.quantile(edge, 0.25, axis=1)) / 24)
        return np.column_stack((stripe.mean(axis=1), broad.mean(axis=1))), strength

    appearances, strength = appearance(points)
    anchor_look, _ = appearance(seedlines)
    _, axis, normal = base._directions(seedlines)
    scale = lengths * gsd
    seedscale = np.linalg.norm(seedlines[:, 1] - seedlines[:, 0], axis=1) * gsd
    eave = distance(roof.boundary, as_points(points.reshape(-1, 2))).reshape(-1, 2) * gsd
    # Strongly typed image edges that already explain the line cannot create a second arm.
    typed = np.array([r["points"] for r in trace["lines"]]).reshape(-1, 2, 2)
    occupied = branch._alignment(points, typed, gsd)
    options = []
    for j, seed in enumerate(seedlines):
        gap = np.linalg.norm(points[:, :, None] - seed, axis=3) * gsd
        arg = gap.reshape(len(points), 4).argmin(axis=1)
        h, k = arg // 2, arg % 2
        rows = np.arange(len(points))
        closest = gap[rows, h, k]
        u = axes * np.where(h[:, None] == 0, 1, -1)
        v = axis[j] * np.where(k[:, None] == 0, 1, -1)
        cosine = (u * v).sum(axis=1)
        normal_gap = (
            abs(
                (seed[k] - points[rows, h])[:, 0] * u[:, 1]
                - (seed[k] - points[rows, h])[:, 1] * u[:, 0]
            )
            * gsd
        )
        ratio = scale / seedscale[j]
        # Both ends must be on inside roof pixels; an approximate mask may omit the eave tip.
        gate = (
            (closest < 1.9)
            & (abs(cosine) < 0.68)
            & (ratio > 0.48)
            & (ratio < 1.95)
            & (strength > 0.18)
            & (occupied < 0.80)
        )
        apex_distance = eave[rows, h]
        far_distance = eave[rows, 1 - h]
        affinity = np.exp(
            -closest / 0.90
            - normal_gap / 2.4
            - abs(np.log(np.maximum(ratio, 1e-5))) * 0.6
            - abs(cosine) * 1.25
        )
        similarity = np.exp(-abs(appearances - anchor_look[j]).mean(axis=1) / 21)
        optical = branch._alignment(
            points, np.array([r["points"] for r in trace["visibleSeams"]]).reshape(-1, 2, 2), gsd
        )
        merit = (
            affinity
            * (0.32 + 0.68 * strength)
            * (0.35 + 0.65 * similarity)
            * (0.75 + 0.25 * np.minimum(1, scores))
            * (0.75 + 0.25 * optical)
        )
        merit *= np.exp(-np.maximum(0, far_distance - apex_distance - 0.25) / 1.8)
        for i in np.flatnonzero(gate):
            options.append((float(merit[i]), j, int(i)))
    return sorted(options, reverse=True)


def repeat_candidates(points, scores, seeds, trace, photo, roof, gsd, detail=None):
    """Find a second occurrence of a measured crease in another wing of the same roof."""
    if not seeds or not len(points):
        return []
    import cv2

    seedlines = np.asarray([r["points"] for r in seeds])
    folds = np.asarray(
        [r["points"] for r in trace["lines"] if r["kind"] in ("hip", "ridge")]
    ).reshape(-1, 2, 2)
    chip, origin, factor = detail[:3] if detail else (photo, np.zeros(2), 1.0)
    offset = (0.5 - origin) * factor - 0.5
    lo = np.maximum(
        0, np.floor(np.asarray(roof.bounds[:2]) * factor + offset - 2.0 * factor / gsd).astype(int)
    )
    hi = np.minimum(
        chip.size,
        np.ceil(np.asarray(roof.bounds[2:]) * factor + offset + 2.0 * factor / gsd).astype(int),
    )
    gray = np.array(chip.crop((*lo, *hi)).convert("L"), np.float32)
    lines = np.concatenate((points, seedlines, folds))
    length, ax, norm = base._directions(lines)
    reverse = ax[:, 0] < 0
    ax[reverse] *= -1
    norm[reverse] *= -1
    coords = lines[:, :1] + np.linspace(0.10, 0.90, 9)[None, :, None] * (
        lines[:, 1:] - lines[:, :1]
    )
    widths = np.linspace(-1.35, 1.35, 15)
    at = (
        (coords[:, :, None] + norm[:, None, None] * widths[None, None, :, None] / gsd) * factor
        + offset
        - lo
    )
    at = at.reshape(len(lines), -1, 2).astype(np.float32)
    sampled = cv2.remap(
        gray, at[:, :, 0], at[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(len(lines), 9, -1)
    profiles = np.median(sampled, axis=1)
    profiles -= profiles.mean(axis=1, keepdims=True)
    magnitude = np.linalg.norm(profiles, axis=1)
    profiles /= np.maximum(magnitude[:, None], 1e-6)
    lens = length[: len(points)] * gsd
    mid = points.mean(axis=1)
    claimed = branch._alignment(points, folds, gsd)
    options = []
    for j, seed in enumerate(seedlines):
        k = len(points) + j
        ratio = lens / (length[k] * gsd)
        sep = np.linalg.norm(mid - seed.mean(axis=0), axis=1) * gsd
        normal_dist = abs((mid - seed.mean(axis=0)) @ norm[k]) * gsd
        cosine = ax[: len(points)] @ ax[k]
        # Align the sign of the two profiles before comparing the illuminated sides.
        corr = np.where(
            cosine >= 0,
            profiles[: len(points)] @ profiles[k],
            profiles[: len(points), ::-1] @ profiles[k],
        )
        amplitude = np.minimum(magnitude[: len(points)], magnitude[k]) / np.maximum(
            1, np.maximum(magnitude[: len(points)], magnitude[k])
        )
        gate = (
            (abs(cosine) > 0.973)
            & (sep > 2)
            & (sep < 17)
            & (normal_dist > 1.1)
            & (ratio > 0.57)
            & (ratio < 1.8)
            & (magnitude[: len(points)] > 8)
            & (claimed < 0.75)
        )
        score = (
            np.maximum(0, corr) ** 4
            * amplitude**0.65
            * abs(cosine) ** 26
            * np.exp(-abs(np.log(np.maximum(1e-4, ratio))) * 0.6)
            * (0.8 + 0.2 * scores)
        )
        for i in np.flatnonzero(gate):
            options.append((float(score[i]), j, int(i)))
    return sorted(options, reverse=True)


def refine_measured(trace, points, scores, sources, structure, photo, roof, gsd, detail=None):
    if not len(points):
        return {**trace, "branchCandidateCount": 0}
    length, axis, _ = base._directions(points)
    typed = [r for r in trace["lines"] if r["kind"] == "valley"]
    seeds = [r for r in trace["visibleSeams"] if r.get("possibleKind") == "valley"]
    other_seams = [r for r in trace["visibleSeams"] if r.get("possibleKind") != "valley"]
    all_seeds = seeds + typed
    repeated = repeat_candidates(points, scores, all_seeds, trace, photo, roof, gsd, detail)
    repeat_score = np.zeros(len(points))
    for score, _, i in repeated:
        repeat_score[i] = max(repeat_score[i], score)
    measured = []
    search_seeds = []
    for row in seeds:
        anchor = np.asarray(row["points"])
        size = np.linalg.norm(anchor[1] - anchor[0])
        agreement = branch._alignment(points, anchor[None], gsd)
        ratio = length / size
        parallel = abs(axis @ ((anchor[1] - anchor[0]) / size)) > 0.965
        same = (agreement > 0.45) & (ratio >= 0.88) & (ratio <= 1.22) & parallel
        corroborated = (scores > 0.51) | (repeat_score > 0.28)
        ranked = scores * np.minimum(1, agreement * 1.25)
        ids = np.flatnonzero(same & corroborated)
        if len(ids) and row["score"] < 0.85:
            i = ids[np.argmax(ranked[ids])]
            if ranked[i] > 0.52:
                row = {
                    **row,
                    "points": points[i].round(3).tolist(),
                    "previousPoints": row["points"],
                    "measurement": sources[i],
                    "refinedBy": "surveyedBranch",
                }
        measured.append(row)
        # A repeated seam can reveal a longer arm. Use its endpoints only to search for a
        # companion until the optical evidence is strong enough to change the displayed arm.
        longer = np.flatnonzero(
            parallel & (agreement > 0.38) & (ratio >= 1) & (ratio <= 2.05) & (repeat_score > 0.30)
        )
        if len(longer):
            j = longer[np.argmax((agreement**0.25 * repeat_score)[longer])]
            search_seeds.append({**row, "points": points[j].tolist()})
        else:
            search_seeds.append(row)
    trace = {**trace, "visibleSeams": measured + other_seams}
    # A family needs independently located parallel arms. Two detectors measuring the same
    # arm, or two successive pieces of one long seam, cannot establish a repeated wing.
    anchors = search_seeds + typed
    family = []
    if len(anchors) >= 2:
        sl = np.asarray([r["points"] for r in anchors])
        lengths, directions, normals = base._directions(sl)
        cent = sl.mean(axis=1)
        cross = abs(np.einsum("ijk,ik->ij", cent[None] - cent[:, None], normals)) * gsd
        near = np.linalg.norm(cent[None] - cent[:, None], axis=2) * gsd
        relative = np.minimum(lengths[:, None], lengths) / np.maximum(lengths[:, None], lengths)
        neighbours = (
            (abs(directions @ directions.T) > 0.93)
            & (cross > 1.5)
            & (near < 16)
            & (relative > 0.52)
        )
        neighbours &= neighbours.T.copy()
        groups = (neighbours.astype(int) @ neighbours) > 0
        family = [r for r, ok in zip(anchors, (groups & neighbours).any(axis=1), strict=True) if ok]
    out = apply(trace, points, scores, sources, structure, roof, gsd)
    full = [r["points"] for r in out["lines"]]
    # On a repeated wing, prioritise its measured partner over unrelated guesses elsewhere.
    out["visibleSeams"] = [
        r
        for r in out["visibleSeams"]
        if r.get("source") != "surveyedBranch"
        or (not family and not base._redundant(np.asarray(r["points"]), full, gsd))
    ]
    known = [
        np.asarray(r["points"]) for r in out["visibleSeams"] if r.get("possibleKind") == "valley"
    ] + [np.asarray(r["points"]) for r in typed]

    def add(options, method, cut, limit):
        used = set()
        for merit, j, i in options:
            if merit < cut or len(used) >= limit:
                break
            if j in used:
                continue
            used.add(j)
            xy = points[i].round(3)
            if base._redundant(xy, known, gsd):
                continue
            if method == "repeatedReturn" and any(same_arm(xy, old, gsd) for old in known):
                continue
            out["visibleSeams"].append(
                dict(
                    id=f"{method}-{j}-{i}",
                    possibleKind="valley",
                    source=method,
                    points=xy.tolist(),
                    score=round(merit, 5),
                    measurement=sources[i],
                )
            )
            known.append(xy)

    if not family:
        add(repeated, "repeatedReturn", 0.35, 1)
    if family:
        paired = partner_candidates(points, scores, family, trace, photo, roof, gsd, detail)
        add(paired, "pairedReturn", 0.12, 3)
        # A repeated, independently measured arm is also useful outside the paired family.
        add(repeated, "repeatedReturn", 0.35, 1)
    return out


def same_arm(line, other, gsd):
    a, b = np.asarray(line) * gsd, np.asarray(other) * gsd
    u, v = a[1] - a[0], b[1] - b[0]
    la, lb = np.linalg.norm(u), np.linalg.norm(v)
    if min(la, lb) < 1e-6 or abs(u @ v) < 0.965 * la * lb:
        return False
    u = u / la
    delta = b - a[0]
    gap = abs(delta[:, 0] * u[1] - delta[:, 1] * u[0]).mean()
    along = delta @ u
    shared = min(la, along.max()) - max(0, along.min())
    return gap < 0.78 and shared > 0.6 * min(la, lb)

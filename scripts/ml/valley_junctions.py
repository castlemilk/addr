"""Measure two oblique returns on the same side of a ridge endpoint in the source aerial."""

from functools import lru_cache

import cv2
import numpy as np

from . import fold_retrace as base
from . import fold_valleys
from . import valley_branches as branch


def segment_pool(photo, roof, gsd):
    detected, x, _ = fold_valleys.candidates(photo, roof, gsd)
    if not len(detected):
        return branch.EMPTY, np.empty(0)
    survey = base.probabilities(
        fold_valleys.features(photo, roof, gsd, detected, x), fold_valleys.checkpoint()[0]
    )[:, 1]
    origin = np.floor(roof.bounds[:2]).astype(int) - 3
    high = np.ceil(roof.bounds[2:]).astype(int) + 4
    gray = np.asarray(photo.crop((*origin, *high)).convert("L"))
    raw = branch._optical(gray, origin, roof, gsd)
    points, order = branch._unique(
        np.concatenate((detected, raw)), np.arange(len(detected) + len(raw)), gsd
    )
    return points, np.r_[survey, np.zeros(len(raw))][order]


def strip_signals(photo, roof, gsd, points):
    origin = np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - int(2 / gsd) - 1)
    high = np.minimum(photo.size, np.ceil(roof.bounds[2:]).astype(int) + int(2 / gsd) + 2)
    gray = np.asarray(photo.crop((*origin, *high)).convert("L"), np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), max(0.52, 0.12 / gsd))
    length, u, n = base._directions(points)
    widths = np.array([-0.65, -0.25, 0, 0.25, 0.65])
    stations = np.linspace(0.10, 0.90, 9)
    at = points[:, :1] + (stations * length[:, None])[:, :, None] * u[:, None]
    at = at[:, :, None] + widths[None, None, :, None] / gsd * n[:, None, None] - origin
    at = at.reshape(len(points), -1, 2).astype(np.float32)
    along = cv2.remap(
        gray, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(len(points), len(stations), len(widths))
    left, centre, right = along[:, :, :2], along[:, :, 2:3], along[:, :, -2:][:, :, ::-1]
    stripe = centre - (left + right) / 2
    contrast = right - left
    edge = np.maximum(abs(contrast), 2 * abs(stripe)).max(axis=2)
    strength = np.sqrt(edge.mean(axis=1) * np.quantile(edge, 0.25, axis=1))
    return np.column_stack(
        (strength, stripe.mean(axis=1), abs(contrast.mean(axis=1)), edge.std(axis=1))
    )


def junction_features(points, appearance, roof, gsd):
    """Return the best two-sided ridge-end observation for each arm, independent of its endpoint order."""
    length, axes, _ = base._directions(points)
    error = base._corners(roof, points, axes, gsd)[1]
    metres = length * gsd
    best = np.zeros((len(points), 8))
    mates = np.full(len(points), -1)
    strengths = np.minimum(1, appearance[:, 0] / 16)
    for ri in np.flatnonzero((metres >= 1.8) & (error < 0.68)):
        for start in (0, 1):
            node = points[ri, start]
            toward = axes[ri] * (1 if start == 0 else -1)
            gap = np.linalg.norm(points - node, axis=2) * gsd
            end = gap.argmin(axis=1)
            ids = np.flatnonzero((gap.min(axis=1) < 2.1) & (metres >= 1.25) & (error > 0.65))
            if len(ids) < 2:
                continue
            a = (points[ids, end[ids]] - node) * gsd
            arm = axes[ids] * (1 - 2 * end[ids, None])
            cosine = arm @ toward
            cross = arm[:, 0] * toward[1] - arm[:, 1] * toward[0]
            ok = (cosine > 0.36) & (cosine < 0.91)
            # Intersection of measured supporting lines. Permit the strip to stop short of the joint.
            across = a[:, 0] * toward[1] - a[:, 1] * toward[0]
            along_arm = -across / np.where(abs(cross) > 0.1, cross, 1)
            along_ridge = a @ toward + along_arm * cosine
            ok &= (abs(along_arm) < 1.65) & (abs(along_ridge) < 1.65)
            left, right = np.flatnonzero(ok & (cross > 0)), np.flatnonzero(ok & (cross < 0))
            if not len(left) or not len(right):
                continue
            span = metres[ids]
            arm_fit = (
                np.exp(-abs(cosine - 2**-0.5) * 3.2 - abs(along_arm) / 1.05)
                * np.minimum(1, span / 2.8)
                * (0.40 + 0.60 * strengths[ids])
            )
            for side, others in ((left, right), (right, left)):
                an, bn = along_ridge[side, None], along_ridge[others]
                balance = np.minimum(span[side, None], span[others]) / np.maximum(
                    span[side, None], span[others]
                )
                score = (
                    np.sqrt(arm_fit[side, None] * arm_fit[others])
                    * np.exp(-abs(an - bn) / 1.10 - (abs(an) + abs(bn)) / 2.7)
                    * (0.65 + 0.35 * balance)
                    * np.minimum(1, metres[ri] / 3.2)
                    * (0.45 + 0.55 * strengths[ri])
                )
                m = score.argmax(axis=1)
                q = score[np.arange(len(side)), m]
                ix = ids[side]
                take = q > best[ix, 0]
                if take.any():
                    i, j, ix = side[take], others[m[take]], ix[take]
                    best[ix] = np.column_stack(
                        (
                            q[take],
                            arm_fit[i],
                            arm_fit[j],
                            np.full(len(ix), strengths[ri]),
                            abs(along_ridge[i] - along_ridge[j]),
                            metres[ids[j]],
                            np.full(len(ix), metres[ri]),
                            cosine[i],
                        )
                    )
                    mates[ix] = ids[j]
    return best, mates


def measurements(photo, roof, gsd):
    points, survey = segment_pool(photo, roof, gsd)
    if not len(points):
        return points, np.empty((0, 0)), np.empty(0, dtype=int)
    app = strip_signals(photo, roof, gsd, points)
    context, mates = junction_features(points, app, roof, gsd)
    length, axes, _ = base._directions(points)
    shape = base._corners(roof, points, axes, gsd)
    concave, convex, in_along, out_along = fold_valleys._corner_context(roof, points, axes, gsd)
    return (
        points,
        np.column_stack(
            (
                context,
                survey,
                np.log1p(length * gsd),
                shape[1],
                concave,
                convex,
                in_along,
                out_along,
                app,
            )
        ).astype(np.float32),
        mates,
    )


def registered_returns(trace, detail, roof, gsd):
    """Recheck a proposed arm against independently merged strips in the registered finer aerial."""
    from shapely.affinity import affine_transform

    from .valley_branch_model import same_arm

    rows = trace["visibleSeams"]
    paired = [r for r in rows if r.get("source") == "pairedReturn"]
    anchors = [
        r for r in rows if r.get("possibleKind") == "valley" and r.get("source") == "finerAerial"
    ]
    if not detail or not paired or not anchors:
        return rows
    chip, origin, factor = detail[:3]
    offset = (0.5 - origin) * factor - 0.5
    poly = affine_transform(roof, [factor, 0, 0, factor, *offset])
    detected, _, _ = fold_valleys.candidates(chip, poly, gsd / factor)
    if not len(detected):
        return rows
    strength = strip_signals(chip, poly, gsd / factor, detected)[:, 0]
    points = (detected - offset) / factor
    size, axes, _ = base._directions(points)
    anchors = np.array([r["points"] for r in anchors])
    anchor_size, anchor_axes, anchor_normal = base._directions(anchors)
    updates = {}
    for row in paired:
        old = np.array(row["points"])
        if branch._alignment(old[None], points, gsd)[0] >= 0.50:
            continue
        # Locate the incoming branch in the sharper photograph, including a short
        # extension beyond its original stripe. This permits a step between the two ends.
        dist = np.linalg.norm(anchors[:, :, None] - old, axis=3) * gsd
        old_size, old_axis, _ = base._directions(old[None])
        adjacent = (abs(anchor_axes @ old_axis[0]) < 0.70) & (dist.min(axis=(1, 2)) < 2.0)
        if not adjacent.any():
            continue
        j = np.argmin(np.where(adjacent, dist.min(axis=(1, 2)), np.inf))
        tip = dist[j].min(axis=1).argmin()
        rel = points - anchors[j, 0]
        along = rel @ anchor_axes[j]
        shared = np.maximum(
            0, np.minimum(anchor_size[j], along.max(axis=1)) - np.maximum(0, along.min(axis=1))
        )
        across = abs(rel @ anchor_normal[j]).mean(axis=1) * gsd
        aligns = abs(axes @ anchor_axes[j])
        ok = (
            (aligns > 0.96)
            & (across < 0.60)
            & (shared > 0.64 * anchor_size[j])
            & (size < 2.3 * anchor_size[j])
        )
        if not ok.any():
            continue
        reward = (
            np.minimum(2, size / anchor_size[j])
            * np.minimum(1, strength / 28)
            * aligns**12
            * np.exp(-across / 0.75)
        )
        i = np.argmax(np.where(ok, reward, -1))
        landing = points[i, along[i].argmin() if tip == 0 else along[i].argmax()]
        gap = np.linalg.norm(points - landing, axis=2).min(axis=1) * gsd
        local = np.linalg.norm(points.mean(axis=1) - old.mean(axis=0), axis=1) * gsd
        angle = abs(axes @ old_axis[0])
        ok = (angle > 0.94) & (gap < 1.35) & (local < 3.2) & (strength > 14)
        ok &= (size > 0.5 * old_size[0]) & (size < 2.2 * old_size[0])
        if not ok.any():
            continue
        merit = np.exp(-gap / 0.85 - local / 5) * angle**10 * np.minimum(1.4, strength / 28)
        for k in np.flatnonzero(ok)[np.argsort(-merit[ok], kind="stable")]:
            if any(
                same_arm(points[k], (updates.get(r["id"]) or r)["points"], gsd)
                for r in rows
                if r["id"] != row["id"] and r.get("possibleKind") == "valley"
            ):
                continue
            updates[row["id"]] = {
                **row,
                "previousPoints": row["points"],
                "points": points[k].round(3).tolist(),
                "refinedBy": "registeredReturn",
                "measurement": "registered detail / merged optical strip",
            }
            break
    return [updates.get(r["id"], r) for r in rows]


def recurring_arms(points, x, mates, seeds, gsd):
    """Seek the same ridge termination on another wing. A reflected roof end can corroborate it."""
    if not seeds:
        return []
    from .valley_branch_model import same_arm

    order = np.argsort(-x[:, 0], kind="stable")
    pairs = []
    for i in order:
        if x[i, 0] < 0.12:
            break
        j = mates[i]
        if j < 0 or any(
            same_arm(points[i], points[k], gsd) or same_arm(points[j], points[k], gsd)
            for pair in pairs
            for k in pair[:2]
        ):
            continue
        a, b = points[i], points[j]
        h, k = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
        node = (a[h] + b[k]) / 2
        arms = np.stack((a[1 - h] - a[h], b[1 - k] - b[k]))
        length = np.linalg.norm(arms, axis=1)
        facing = (arms / length[:, None]).sum(axis=0)
        facing /= max(1e-6, np.linalg.norm(facing))
        supported = any(same_arm(arm, seed, gsd) for arm in (a, b) for seed in seeds)
        pairs.append((int(i), int(j), node, facing, length.mean() * gsd, supported))
        if len(pairs) >= 12:
            break
    confirmed = []
    for n, (i, j, center, axis, size, seeded) in enumerate(pairs):
        for other, (_, _, at, unit, length, corroborated) in enumerate(pairs):
            if n == other or not (seeded or corroborated):
                continue
            distance = np.linalg.norm(center - at) * gsd
            if (
                2.2 < distance < 18
                and axis @ unit < -0.93
                and abs((center - at) @ axis) * gsd < 0.66 * distance
                and min(size, length) > 0.5 * max(size, length)
            ):
                confirmed.extend((i, j))
                break
    return list(dict.fromkeys(confirmed))[:4]


@lru_cache(maxsize=1)
def checkpoint():
    import hashlib
    import json
    from io import BytesIO
    from zipfile import BadZipFile

    path = branch.WEIGHTS.with_name("valley-junctions-v4.npz")
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(path.with_suffix(".json").read_bytes())
        if digest != manifest["checkpointSha256"]:
            raise ValueError("Review weights differ from their calibration")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            params = dict(data)
        if (
            float(params["minimum"]) != manifest["reviewMinimum"]
            or float(params["protect"]) != manifest["retainSurveyScore"]
        ):
            raise ValueError("Incomplete review policy")
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        raise base.FoldModelUnavailable("Trained junction ranking is unavailable") from exc
    return params, digest


def refine(trace, photo, roof, gsd, detail=None):
    if not trace.get("branchCandidateCount") or trace["status"] == "outside_training_range":
        return trace
    rows = registered_returns(trace, detail, roof, gsd)
    points, x, mates = measurements(photo, roof, gsd)
    if not len(points):
        return {**trace, "visibleSeams": rows, "junctionChecks": []}
    params, _ = checkpoint()
    learned = branch.probabilities(x, params)
    typed = [r["points"] for r in trace["lines"] if r.get("kind") == "valley"]
    seen = [r["points"] for r in rows if r.get("possibleKind") == "valley"]
    family = recurring_arms(points, x, mates, typed + seen, gsd)
    extra = []
    ranked = []
    for i in family:
        row = dict(
            id=f"return-junction-{i}",
            possibleKind="valley",
            source="ridgeEndReturn",
            points=points[i].round(3).tolist(),
            score=round(float(x[i, 0]), 5),
        )
        ranked.append(row)
        if not base._redundant(points[i], typed + seen, gsd):
            extra.append(row)
            seen.append(row["points"])
    for i in branch.select(points, learned, gsd, minimum=float(params["minimum"]), limit=6):
        ranked.append(
            dict(
                id=f"survey-junction-{i}",
                possibleKind="valley",
                source="junctionRanking",
                points=points[i].round(3).tolist(),
                score=round(float(learned[i]), 5),
            )
        )
    return {
        **trace,
        "visibleSeams": [*rows, *extra],
        "junctionChecks": ranked,
        "retainSurveyScore": float(params["protect"]),
    }

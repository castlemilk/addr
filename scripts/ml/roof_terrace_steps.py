"""Propose terrace boundaries from adjoining eaves and long, visible parapets."""

import numpy as np
from shapely import union_all
from shapely.geometry import LineString
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

from .roof_segment_model import face_data
from .roof_terrace_weights import probabilities


def candidates(reader):
    roof, g = reader.roof, reader.g
    ring = np.asarray(orient(roof.simplify(0.16 / g), sign=1).exterior.coords[:-1])
    n = len(ring)
    if n < 3 or n > 80:
        return np.empty((0, 2, 2))
    before, after = ring - np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0) - ring
    bend = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    recesses = np.flatnonzero(bend < -0.015 / g**2)
    extent = 1.5 * np.hypot(roof.bounds[2] - roof.bounds[0], roof.bounds[3] - roof.bounds[1])
    proposals = {}

    def add(a, b):
        if np.linalg.norm(a - b) * g >= 1.30:
            key = tuple(
                sorted(
                    (
                        tuple(np.rint(a * g / 0.10).astype(int)),
                        tuple(np.rint(b * g / 0.10).astype(int)),
                    )
                )
            )
            proposals.setdefault(key, [a, b])

    def spans(a, b):
        clipped = roof.intersection(LineString([a, b]))
        return [
            p
            for p in getattr(clipped, "geoms", (clipped,))
            if p.geom_type == "LineString" and p.length * g >= 1.3
        ]

    for i in recesses:
        start = ring[i]
        for axis in (before[i], -after[i]):
            axis = axis / np.linalg.norm(axis)
            for part in spans(start - 0.04 / g * axis, start + axis * extent):
                pts = np.asarray(part.coords)
                if np.linalg.norm(pts[0] - start) * g <= 0.12:
                    add(start, pts[-1])
        # A return often terminates at a second corner, including along a small attached level.
        for j in range(n):
            if j in (i, (i - 1) % n, (i + 1) % n):
                continue
            delta = ring[j] - start
            phi = np.arctan2(delta[1], delta[0])
            if abs(np.sin(2 * (phi - reader.axis))) <= 0.35:
                add(start, ring[j])
    # Include two-sided rims in indented outlines and free-standing straight
    # changes of level whose ends are visible nearly all the way to the eave.
    for a, b in reader.edges:
        add(a, b)
    arms = []
    for a, b in reader.segments:
        d = b - a
        size = np.linalg.norm(d)
        if size * g < 2.1:
            continue
        for part in spans(a - d / size * extent, b + d / size * extent):
            ends = np.asarray([part.coords[0], part.coords[-1]])
            delta = np.linalg.norm(ends - [a, b], axis=1) * g
            if delta.max() <= min(1.4, 0.25 * size * g):
                add(*ends)
            elif delta.min() < 0.85 and size * g >= 3:
                k = int(delta.argmin())
                arms.append((ends[k], (b, a)[k]))
    # Two long parapets can form an elbow inside a simple outside perimeter.
    # Each must connect to its own eave and reach their common intersection.
    arms = sorted(arms, key=lambda pair: -np.linalg.norm(np.subtract(*pair)))[:32]
    for i, (a, b) in enumerate(arms):
        ab = b - a
        for c, d in arms[:i]:
            cd = d - c
            if (
                abs(ab @ cd) > 0.30 * np.linalg.norm(ab) * np.linalg.norm(cd)
                or np.linalg.norm(b - d) * g > 1.7
            ):
                continue
            t = np.linalg.solve(np.column_stack((ab, -cd)), c - a)[0]
            meeting = a + t * ab
            if max(np.linalg.norm(meeting - b), np.linalg.norm(meeting - d)) * g < 1.15:
                add(a, meeting)
                add(c, meeting)
    if not proposals:
        return np.empty((0, 2, 2))
    lines = np.asarray(list(proposals.values()))
    near = reader.sample(reader.distance, lines, [-0.45, 0, 0.45], 17)
    interior = (near[:, :, 1] > 0.12).mean(axis=1) >= 0.78
    both = (np.min(near[:, :, [0, 2]], axis=2) > 0.12).mean(axis=1) >= 0.82
    # A narrow gap may lie along an actual step; both flanks must be roof,
    # and the line itself must still fit the supplied footprint.
    bound = roof.buffer(0.015 / g)
    return np.array(
        [
            q
            for q, ok in zip(lines, interior | both, strict=True)
            if ok and bound.covers(LineString(q))
        ]
    ).reshape(-1, 2, 2)


def features(reader, paths):
    g = reader.g
    lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    distance = np.linalg.norm(paths[:, :, None, :] - reader.ring, axis=3).min(axis=2) * g
    sides = reader.sample(reader.distance, paths, [-0.60, 0, 0.60], 19)
    # Check support at small signed offsets as a photographed upstand may be
    # offset from the geometric eave by its thickness or by parallax.
    d = paths[:, 1] - paths[:, 0]
    normal = d[:, ::-1] * [-1, 1] / (lengths[:, None] / g)
    direct = reader.profiles(paths)
    flank = [reader.profiles(paths + shift / g * normal[:, None]) for shift in (-0.30, 0.30)]
    ring = np.asarray(orient(reader.roof.simplify(0.16 / g), sign=1).exterior.coords[:-1])
    v = ring - np.roll(ring, 1, axis=0)
    w = np.roll(ring, -1, axis=0) - ring
    reflex = (v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]) < -0.015 / g**2
    nearest = np.linalg.norm(paths[:, :, None, :] - ring, axis=3)
    closest = nearest.argmin(axis=2)
    run = abs(np.diff(closest, axis=1)[:, 0])
    short = np.minimum(run, len(ring) - run)
    elbow_distance = (
        nearest[:, :, reflex].min(axis=2) * g if reflex.any() else np.full(distance.shape, 20)
    )
    rgb = reader.sample(reader.rgb, paths, [-1.15, -0.65, 0, 0.65, 1.15], 21)
    diff = rgb[:, :, 1] - rgb[:, :, 3]
    color = np.linalg.norm(np.median(diff, axis=1), axis=1)
    consistency = np.max(abs(np.mean(np.sign(diff) * (abs(diff) > 8), axis=1)), axis=1)
    rim = rgb[:, :, 2].mean(axis=2) - np.maximum(
        rgb[:, :, 0].mean(axis=2), rgb[:, :, -1].mean(axis=2)
    )
    beside = [reader.profiles(paths + t / g * normal[:, None]) for t in (-1.0, 1.0)]
    return np.column_stack(
        [
            np.log1p(lengths),
            lengths / (np.sqrt(reader.roof.area) * g),
            reader.alignment(paths),
            distance.min(axis=1),
            distance.max(axis=1),
            (sides[:, :, 1] > 0.3).mean(axis=1),
            (np.min(sides[:, :, [0, 2]], axis=2) > 0.24).mean(axis=1),
            direct,
            np.maximum.reduce([direct, *flank]),
            short,
            elbow_distance.min(axis=1),
            elbow_distance.max(axis=1),
            color,
            consistency,
            (rim > 12).mean(axis=1),
            direct[:, 5] - np.minimum(beside[0][:, 5], beside[1][:, 5]),
            direct[:, 5] - np.maximum(beside[0][:, 5], beside[1][:, 5]),
        ]
    )


def distinct(path, accepted, g):
    line = LineString(path)
    axis = np.subtract(*path) / line.length
    for other in accepted:
        edge = LineString(other)
        if abs(axis @ (np.subtract(*other) / edge.length)) < 0.98:
            continue
        if line.intersection(edge.buffer(0.50 / g, cap_style="flat")).length >= 0.74 * min(
            line.length, edge.length
        ):
            return False
    return True


def measurements(readers, roof, g, weights):
    from .roof_end_surfaces import projections

    all_paths = {}
    for reader in readers:
        for p in candidates(reader) / reader.scale + reader.origin:
            key = tuple(sorted(tuple(v) for v in np.rint(p * g / 0.10).astype(int)))
            all_paths.setdefault(key, p)
    paths = np.array(list(all_paths.values())).reshape(-1, 2, 2)
    if not len(paths):
        return paths, np.empty((0, len(readers))), np.empty(0, bool)
    votes = np.stack(
        [
            probabilities("step", features(r, (paths - r.origin) * r.scale), weights)[:, 1]
            for r in readers
        ],
        axis=1,
    )
    joins = np.array([q[[0, 3]] for q in projections(roof, g)]).reshape(-1, 2, 2)
    short = np.zeros(len(paths), bool)
    for join in joins:
        err = np.minimum(
            np.max(np.linalg.norm(paths - join, axis=2), axis=1),
            np.max(np.linalg.norm(paths - join[::-1], axis=2), axis=1),
        )
        short |= err * g <= 0.43
    return paths, votes, short


def rank_scores(votes):
    # Either camera may reveal a boundary lost to a local shadow. Require
    # support for the same ground line in both when the second view is used.
    return np.sqrt(votes.max(axis=1) * votes.min(axis=1))


def assemble(roof, g, proposals, scores, cuts):
    accepted, scores_kept = [], []
    lengths = np.linalg.norm(proposals[:, 1] - proposals[:, 0], axis=1) * g
    # Resolve nearly tied, overlapping edges in favour of the supported longer span.
    order = np.argsort(scores + 0.05 * np.log1p(lengths))[::-1]
    for i in order:
        if scores[i] < cuts[i]:
            continue
        score = float(scores[i])
        path = proposals[i]
        if not distinct(path, accepted, g):
            continue
        accepted.append(path)
        scores_kept.append(score)
    # Node the rim and accepted steps together. A pair meeting in a T or L can
    # close a terrace even when neither line individually splits the polygon.
    paths = [LineString(p) for p in accepted]
    network = union_all([roof.boundary, *paths], grid_size=0.00001 / g)
    cells = [p for p in polygonize(network) if roof.covers(p.representative_point())]
    if (
        not cells
        or any(p.area * g * g < 0.30 for p in cells)
        or union_all(cells).symmetric_difference(roof).area * g * g > 0.004
    ):
        cells = [roof]
    borders = union_all([p.boundary for p in cells]).buffer(0.06 / g)
    marks = []
    for path, score in zip(paths, scores_kept, strict=True):
        if borders.covers(path):
            marks.append(
                dict(
                    id=f"terrace-step-{len(marks) + 1}",
                    kind="terrace-step",
                    points=np.asarray(path.coords).round(5).tolist(),
                    score=round(score, 3),
                )
            )
    return [dict(face_data(p, i, g), form="low-slope region") for i, p in enumerate(cells)], marks


def partition(readers, roof, g, card, weights):
    from .roof_end_surfaces import projections
    from .roof_terrace_annex import features as annex_features

    proposals, votes, short = measurements(readers, roof, g, weights)
    scores = rank_scores(votes) if len(votes) else np.empty(0)
    view = "paired" if len(readers) > 1 else "single"
    cut = card["stepsByView"][view]
    cuts = np.where(short, cut["return"], cut["other"])
    policy = card["annex"]["policy"]
    annex_cut = policy[view]["cut"]
    use_primary = annex_cut is None and view == "paired"
    if use_primary:
        annex_cut = policy["primaryWithVeto"]["cut"]
    joint_cut = policy["surfaceAndSeam"]["cut"]
    review = []
    review_cut = policy["review"]["cut"]
    if annex_cut is not None or joint_cut is not None or review_cut is not None:
        for shape in projections(roof, g):
            x = [annex_features(r, shape) for r in readers]
            if any(v is None for v in x):
                continue
            p = probabilities("annex", np.stack(x), weights)[:, 1]
            score = p[0] if use_primary else rank_scores(p[None])[0]
            passed = (
                annex_cut is not None and score >= annex_cut and (not use_primary or p.min() >= 0.5)
            )
            if not passed and (joint_cut is not None or review_cut is not None):
                edge = [
                    probabilities(
                        "step", features(r, (shape[None, [0, 3]] - r.origin) * r.scale), weights
                    )[0, 1]
                    for r in readers
                ]
                score = rank_scores(np.sqrt(p * np.array(edge))[None])[0]
                passed = joint_cut is not None and score >= joint_cut
                if not passed and review_cut is not None and score >= review_cut:
                    review.append(
                        dict(
                            id=f"terrace-review-{len(review) + 1}",
                            kind="terrace-step",
                            points=shape[[0, 3]].tolist(),
                            score=round(float(score), 3),
                        )
                    )
            if passed:
                proposals = np.concatenate([proposals, shape[None, [0, 3]]])
                scores = np.append(scores, score)
                cuts = np.append(cuts, score)
    faces, marks = assemble(roof, g, proposals, scores, cuts)
    accepted = [q["points"] for q in marks]
    return faces, marks, [q for q in review if distinct(q["points"], accepted, g)]

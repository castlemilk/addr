"""Propose crease spans where a smaller pitch meets a larger roof, in ground metres."""

import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry.polygon import orient


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def units(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def corners(roof):
    shape = orient(roof.simplify(0.16, preserve_topology=True), sign=1)
    points, axes, reflex, widths = [], [], [], []
    for ring in [shape.exterior, *shape.interiors]:
        points_ = np.asarray(ring.coords[:-1])
        edges = np.roll(points_, -1, axis=0) - points_
        u = units(edges)
        prev = np.roll(u, 1, axis=0)
        turn = cross(prev, u)
        sizes = np.linalg.norm(edges, axis=1)
        valid = (abs(turn) > 0.38) & (np.minimum(sizes, np.roll(sizes, 1)) > 0.28)
        points.extend(points_[valid])
        axes.extend((units(u - prev) * np.sign(turn)[:, None])[valid])
        reflex.extend(turn[valid] < 0)
        widths.extend(np.sort(np.stack((sizes, np.roll(sizes, 1)), axis=1), axis=1)[valid])
    return (
        np.asarray(points).reshape(-1, 2),
        np.asarray(axes).reshape(-1, 2),
        np.asarray(reflex, bool),
        np.asarray(widths).reshape(-1, 2),
    )


def observed(view, g):
    edges = (view.segments / view.scale + view.origin) * g
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    edges = edges[np.argsort(-lengths, kind="stable")[:72]]
    u = units(edges[:, 1] - edges[:, 0])
    a, b = np.triu_indices(len(edges), k=1)
    denom = cross(u[a], u[b])
    keep = abs(denom) > 0.40
    a, b, denom = a[keep], b[keep], denom[keep]
    delta = edges[b, 0] - edges[a, 0]
    ta, tb = cross(delta, u[b]) / denom, cross(delta, u[a]) / denom
    le = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    # At least one physical arm must terminate here; two textures that simply cross
    # halfway along their lengths do not establish a roof junction.
    end_a = np.minimum(abs(ta), abs(ta - le[a]))
    end_b = np.minimum(abs(tb), abs(tb - le[b]))
    keep = (
        (ta >= -0.5)
        & (ta <= le[a] + 0.5)
        & (tb >= -0.5)
        & (tb <= le[b] + 0.5)
        & (np.minimum(end_a, end_b) < 0.48)
    )
    nodes = edges[a[keep], 0] + ta[keep, None] * u[a[keep]]
    priority = (np.minimum(le[a], le[b]) * abs(denom) / (1 + end_a * end_b))[keep]
    kept = []
    for point in nodes[np.argsort(-priority, kind="stable")]:
        if not kept or np.linalg.norm(np.asarray(kept) - point, axis=1).min() > 0.3:
            kept.append(point)
    return edges, np.asarray(kept[:60]).reshape(-1, 2)


def proposals(shape, geometry, captures, prior):
    points, axes, reflex, _ = geometry
    old = np.asarray(
        [
            q["points"]
            for q in prior
            if q["kind"] in ("hip", "ridge", "valley") and len(q["points"]) == 2
        ],
        float,
    ).reshape(-1, 2, 2)
    packs = []
    for edges, nodes in captures:
        optical_nodes = nodes
        if len(old):
            nodes = np.unique(np.vstack((nodes, old.reshape(-1, 2))).round(5), axis=0)
        for i in np.flatnonzero(reflex):
            p, axis = points[i], axes[i]

            def from_corner(ends, p=p, axis=axis):
                delta = ends - p
                valid = (units(delta) @ axis > 0.54) & (np.linalg.norm(delta, axis=1) < 16)
                q = ends[valid]
                if len(q):
                    packs.append(np.stack((np.broadcast_to(p, q.shape), q), axis=1))

            from_corner(nodes)
            # The two bisectors meeting at a wing crest can be different lengths.
            denom = cross(axis, axes)
            valid = abs(denom) > 0.35
            delta = points[valid] - p
            a, b = cross(delta, axes[valid]) / denom[valid], cross(delta, axis) / denom[valid]
            use = (a > 0.45) & (a < 16) & (b > 0.3) & (b < 16)
            from_corner(p + a[use, None] * axis)
            if len(edges):
                near = np.linalg.norm(edges - p, axis=2)
                idx = np.flatnonzero(near.min(1) < 1.55)
                far_end = near[idx].argmax(1)
                from_corner(edges[idx, far_end])
                from_corner(p + edges[idx, far_end] - edges[idx, 1 - far_end])
            # A third plane can intercept a valley partway along an observable ridge.
            contacts = np.concatenate((edges, old))
            seg = contacts[:, 1] - contacts[:, 0]
            denom = cross(axis, seg)
            valid = abs(denom) > 0.35 * np.linalg.norm(seg, axis=1)
            d = contacts[valid, 0] - p
            a, b = cross(d, seg[valid]) / denom[valid], cross(d, axis) / denom[valid]
            use = (a > 0.45) & (a < 16) & (b >= -0.02) & (b <= 1.02)
            from_corner(p + a[use, None] * axis)
        if len(edges):
            packs.append(edges)
            # Intersections inside the eave (including short offsets at a stepped wing)
            # can have both ends on another crease. Anchor each end to an observed fork.
            if len(nodes):
                distances = np.linalg.norm(edges[:, :, None] - nodes, axis=3)
                nearest = nodes[distances.argmin(2)]
                for limit in (0.55, 1.15):
                    packs.append(np.where((distances.min(2) < limit)[:, :, None], nearest, edges))
                a, b = np.triu_indices(len(optical_nodes), 1)
                near = np.linalg.norm(optical_nodes[a] - optical_nodes[b], axis=1)
                use = (near >= 0.55) & (near <= 3.6)
                packs.append(np.stack((optical_nodes[a[use]], optical_nodes[b[use]]), axis=1))
    if not packs:
        return np.empty((0, 2, 2))
    paths = np.concatenate(packs)
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    paths = paths[(length >= 0.55) & (length <= 17)]
    keys = np.rint(paths / 0.18).astype(int)
    reverse = (keys[:, 0, 0] > keys[:, 1, 0]) | (
        (keys[:, 0, 0] == keys[:, 1, 0]) & (keys[:, 0, 1] > keys[:, 1, 1])
    )
    keys[reverse] = keys[reverse, ::-1]
    ix = np.unique(keys.reshape(-1, 4), axis=0, return_index=True)[1]
    paths = paths[np.sort(ix)]
    return paths[covers(shape.buffer(0.0005), linestrings(paths))]


def optical(view, paths, g, evidence):
    edges, nodes = evidence
    local = (paths / g - view.origin) * view.scale
    profiles = view.sample(view.gray, local, [-0.72, -0.36, -0.16, 0, 0.16, 0.36, 0.72], 15)
    centre = profiles[:, :, 3]
    cols = []
    for i in (0, 1, 2):
        left, right = profiles[:, :, i], profiles[:, :, -1 - i]
        diff = left - right
        trough = np.minimum(left, right) - centre
        cols.extend(
            (
                abs(np.mean(diff, 1)),
                np.mean(abs(diff), 1),
                np.std(diff, 1),
                np.median(trough, 1),
                np.quantile(trough, 0.75, axis=1),
                np.mean(np.maximum(left, right) - centre, 1),
            )
        )
    texture = np.ptp(profiles, axis=2)
    cols.extend(
        (
            np.quantile(texture, 0.25, axis=1),
            texture.mean(1),
            np.minimum(texture[:, :4].mean(1), texture[:, -4:].mean(1)),
            np.std(centre, 1),
            np.min(centre, 1),
        )
    )
    d = view.sample(view.distance, local, [0], 9)[:, :, 0]
    cols.extend((np.min(d[:, [0, -1]], 1), np.max(d[:, [0, -1]], 1), d[:, 4]))
    if len(edges):
        v = units(paths[:, 1] - paths[:, 0])
        eu = units(edges[:, 1] - edges[:, 0])
        delta = edges[None] - paths[:, None, :1]
        off = abs(cross(delta, v[:, None, None, :]))
        along = np.einsum("nepi,ni->nep", delta, v)
        lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
        span = (
            np.minimum(lengths[:, None], np.max(along, 2)) - np.maximum(0, np.min(along, 2))
        ).clip(0) / lengths[:, None]
        consent = abs(v @ eu.T)
        for gap, angle in ((0.24, 0.96), (0.48, 0.92), (0.7, 0.88)):
            share = np.where((off.mean(2) < gap) & (consent > angle), span, 0)
            cols.append(share.max(1))
    else:
        cols.extend([np.zeros(len(paths))] * 3)
    gap = (
        np.min(np.linalg.norm(paths[:, :, None] - nodes, axis=3), axis=2)
        if len(nodes)
        else np.full(paths.shape[:2], 20.0)
    )
    cols.extend((gap.min(1).clip(0, 8), gap.max(1).clip(0, 8)))
    # A smaller crest terminates into the main pitch. Measure transverse arms at
    # each end and whether the same tonal transition continues past the supposed stop.
    u = units(paths[:, 1] - paths[:, 0])
    arms = []
    for end in (0, 1):
        stop = paths[:, end]
        if len(edges):
            offset = stop[:, None] - edges[None, :, 0]
            reach = (offset * eu).sum(2)
            edge_len = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
            lateral = abs(cross(offset, eu))
            dist = np.hypot(lateral, np.maximum(0, np.maximum(-reach, reach - edge_len)))
            end_gap = np.hypot(lateral, np.minimum(abs(reach), abs(reach - edge_len)))
            direction = abs(u @ eu.T)
            transverse = direction < 0.91
            at_stop = (dist < 0.55) & transverse
            arms.append(
                np.stack(
                    (
                        np.where(transverse, dist, 8).min(1).clip(0, 8),
                        np.where(transverse, end_gap, 8).min(1).clip(0, 8),
                        at_stop.sum(1).clip(0, 8),
                        np.where(at_stop, edge_len, 0).max(1).clip(0, 15),
                    ),
                    axis=1,
                )
            )
        else:
            arms.append(np.tile([8, 8, 0, 0], (len(paths), 1)))
        outward = u * (1 if end else -1)
        through = np.stack((stop + 0.16 * outward, stop + 0.85 * outward), axis=1)
        t = view.sample(view.gray, (through / g - view.origin) * view.scale, [-0.42, 0, 0.42], 5)
        margin = abs((t[:, :, 0] - t[:, :, -1]).mean(1))
        arms[-1] = np.column_stack((arms[-1], margin))
    cols.extend(np.minimum(*arms).T)
    cols.extend(np.maximum(*arms).T)
    return np.stack(cols, axis=1)


def design(paths, geometry, shape, views, captures, g):
    p, axis, reflex, widths = geometry
    ds = paths[:, 1] - paths[:, 0]
    length = np.linalg.norm(ds, axis=1)
    u = units(ds)
    cols = [
        length,
        np.full(len(paths), shape.area**0.5),
        np.full(len(paths), shape.area / shape.convex_hull.area),
        np.full(len(paths), reflex.sum()),
        np.full(len(paths), len(p)),
    ]
    for mask in (reflex, ~reflex):
        if mask.any():
            distances = np.linalg.norm(paths[:, :, None] - p[mask], axis=3)
            n = distances.shape[2]
            end, i = divmod(distances.reshape(len(paths), -1).argmin(1), n)
            direction = u * (1 - 2 * end[:, None])
            cols.extend(
                (
                    distances.min((1, 2)),
                    distances.min(2).max(1),
                    np.sum(direction * axis[mask][i], axis=1),
                    widths[mask][i, 0],
                    widths[mask][i, 1],
                    length / np.maximum(0.4, widths[mask][i, 0]),
                )
            )
        else:
            cols.extend([np.full(len(paths), v) for v in (30, 30, -1, 0, 0, 0)])
    cols.append(np.abs(np.sin(2 * (np.arctan2(ds[:, 1], ds[:, 0]) - views[0].axis))))
    measured = np.stack([optical(v, paths, g, c) for v, c in zip(views, captures, strict=True)])
    context = []
    for v in views:
        if not hasattr(v, "_cross_pitch_context"):
            inside = v.gray[v.distance > 0.4]
            v._cross_pitch_context = np.r_[
                v.relief_features(), len(v.segments), np.std(inside) if inside.size else 0
            ]
        context.append(v._cross_pitch_context)
    return np.column_stack(
        [
            *cols,
            measured.mean(0),
            measured.min(0),
            np.tile(np.mean(context, axis=0), (len(paths), 1)),
        ]
    ).astype(np.float32)


def sample(roof, g, views, lines=(), extra=()):
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    geometry = corners(shape)
    captures = [observed(v, g) for v in views]
    prior = [{**q, "points": np.asarray(q["points"]) * g} for q in lines]
    paths = proposals(shape, geometry, captures, prior)
    added = np.asarray(extra, float).reshape(-1, 2, 2) * g
    if len(added):
        paths = np.concatenate((paths, added))
    if not len(paths):
        return paths, np.empty((0, 0), np.float32)
    features = np.concatenate(
        [
            design(chunk, geometry, shape, views, captures, g)
            for chunk in np.array_split(paths, 1 + len(paths) // 240)
        ]
    )
    return paths / g, features

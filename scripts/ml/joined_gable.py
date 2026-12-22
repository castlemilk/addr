"""Compare finite cross-building ridge paths in wall-aligned imagery and the complete outline."""

import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import LineString

from . import gable_roof_form as roof_form
from . import hipped_crest_path as hip_ends
from . import joined_gable_field as field
from . import ridge_selection as parent

geo = parent.base
OUT = field.OUT


def at(f, a, points):
    xy = f.project(points)
    shape = xy.shape[:-1]
    flat = xy.reshape(-1, 2).astype("float32")
    values = [
        cv2.remap(
            a, part[:, 0, None], part[:, 1, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        ).ravel()
        for part in np.array_split(flat, max(1, (len(flat) + 9999) // 10000))
    ]
    return np.concatenate(values).reshape(shape)


def axis_features(f, heat, tracks):
    start, end = tracks[:, 0], tracks[:, 1]
    dist = np.linalg.norm(end - start, axis=1)
    u = (end - start) / np.maximum(0.01, dist)[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)
    center = start[:, None] + np.linspace(0.035, 0.965, 14)[None, :, None] * (end - start)[:, None]
    offset = np.array([-0.85, -0.44, 0, 0.44, 0.85])
    stripe = center[:, :, None] + offset[None, None, :, None] * n[:, None, None]
    values = []
    for k in (0, 1):
        q = at(f, heat[k], stripe)
        c = q[:, :, 2]
        for sl in (slice(None), slice(0, 5), slice(-5, None)):
            s = c[:, sl]
            band = q[:, sl]
            values.extend(
                [
                    s.mean(1),
                    np.quantile(s, 0.22, axis=1),
                    (s - band[:, :, [0, 4]].max(2)).mean(1),
                    (band[:, :, 3] - band[:, :, 1]).mean(1),
                ]
            )
    for k in (0, 1, 3):
        pts = end[:, None] + np.array([-1.3, -0.65, 0, 0.65, 1.3])[None, :, None] * u[:, None]
        values.extend(at(f, heat[k], pts).T)
    # The original two exposures contribute their own centre and shoulder contrasts.
    for rgb in (f.x[:3], f.x[3:6]):
        q = at(f, rgb.mean(0), stripe)
        values.extend(
            [
                np.mean(q[:, :, 4] - q[:, :, 0], 1),
                np.std(q[:, :, 4] - q[:, :, 0], 1),
                np.mean(abs(q[:, :, 3] - q[:, :, 1]), 1),
                np.median(q[:, :, 2] - (q[:, :, 0] + q[:, :, 4]) * 0.5, axis=1),
            ]
        )
    values.extend([at(f, f.x[10], center).mean(1), at(f, f.x[9], center).mean(1), dist])
    return np.column_stack(values)


def options(f, heat, oldpaths, oldrank):
    rays = []

    def offer(atwall, v, priority):
        if all(np.linalg.norm(atwall - a) > 0.17 or u @ v < 0.998 for a, u, _ in rays):
            rays.append((atwall.copy(), v.copy(), float(priority)))

    if len(oldpaths):
        for j in np.argsort(-oldrank, kind="stable"):
            path = oldpaths[j]
            v = geo.unit(path[1, 1] - path[1, 0])
            if len(rays) >= 10:
                break
            offer(path[1, 0], v, oldrank[j])
    for a, b, n in f.walls[:4]:
        tangent = geo.unit(b - a)
        size = np.linalg.norm(b - a)
        poss = a + np.linspace(0.055, 0.945, max(9, min(125, int(size / 0.14))))[:, None] * (b - a)
        vote = at(f, heat[2], poss) + 0.25 * at(f, heat[1], poss) + 0.12 * at(f, f.x[10], poss)
        selected = []
        for i in np.argsort(-vote, kind="stable"):
            if all(np.linalg.norm(poss[i] - s) > 0.70 for s in selected):
                selected.append(poss[i])
            if len(selected) >= 3:
                break
        # Long exterior sides supply an additional bearing when the party wall is oblique.
        edges = np.concatenate([f.near.edges, f.far.edges])
        vec = edges[:, 1] - edges[:, 0]
        lengths = np.linalg.norm(vec, axis=1)
        directions = vec / np.maximum(0.02, lengths)[:, None]
        angles = [n]
        for k in np.argsort(-lengths):
            v = directions[k] * np.sign(directions[k] @ n)
            if v @ n > 0.83 and all(v @ w < 0.9985 for w in angles):
                angles.append(v)
            if len(angles) >= 3:
                break
        for point in [*selected, (a + b) * 0.5]:
            for v in angles:
                offer(point, v, 0.65)
        # Test the other side of a ridge cap. Move the contact along the wall so
        # both segments still meet the same physical edge.
        for point, v, pri in list(rays[:7]):
            if (
                abs((point - a) @ n) > 0.20
                or (point - a) @ tangent < 0
                or (point - b) @ tangent > 0
            ):
                continue
            for delta in (-0.68, -0.32, 0.32, 0.68):
                p = point + delta * tangent
                if 0.08 < (p - a) @ tangent < size - 0.08:
                    offer(p, v, pri * 0.8)
    result = []
    for joint, u, _ in rays[:50]:
        s = geo.side_span(f.near, joint, -u)
        t = geo.side_span(f.far, joint, u)
        if s is None or t is None or np.linalg.norm(s[0] - t[0]) > 0.28:
            continue

        def stops(path, direction, arm, contact):
            origin = path[0]
            length = np.linalg.norm(path[1] - origin)
            if length < 1.9:
                return []
            t = np.linspace(1.85, length, max(3, min(140, int(length / 0.16))))
            points = origin + t[:, None] * direction
            term = at(f, heat[3], points)
            center = at(f, heat[1], points)
            # At a hip, the distance to the remote eave equals the run to a side eave.
            # Sample across the ridge to measure the side eaves independently.
            perp = geo.normal(direction)
            off = np.arange(0.2, 15.0, 0.35)
            run = []
            for sign in (-1, 1):
                xy = points[:, None] + sign * off[None, :, None] * perp
                mask = at(f, np.maximum(f.x[6], f.x[7]), xy) > 0.5
                run.append(np.cumprod(mask, axis=1).sum(1) * 0.35 + 0.02)
            half = np.mean(run, axis=0)
            hip = np.argmin(abs(length - t - half))
            priority = term + 0.22 * center
            picks = [len(t) - 1, hip]
            for j in np.argsort(-priority, kind="stable"):
                if all(abs(t[j] - t[k]) > 0.80 for k in picks):
                    picks.append(int(j))
                if len(picks) >= 4:
                    break
            distances = list(dict.fromkeys(float(t[i]) for i in picks))

            def add(value):
                if 1.85 <= value <= length + 0.10 and all(abs(value - z) > 0.35 for z in distances):
                    distances.append(min(value, length))

            # A change of centre line should not discard a well supported stop on a
            # competing, parallel trace. Carry its station across to the new ray.
            if len(oldpaths):
                source = oldpaths[:, arm, 0 if arm == 0 else 1]
                remote = source - origin
                track = (
                    oldpaths[:, arm, 0 if arm == 0 else 1] - oldpaths[:, arm, 1 if arm == 0 else 0]
                )
                heading = track @ direction / np.maximum(0.01, np.linalg.norm(track, axis=1))
                select = (
                    (heading > 0.988)
                    & (np.abs(remote @ perp) < 1.35)
                    & (np.linalg.norm(oldpaths[:, 1, 0] - contact, axis=1) < 1.5)
                )
                ix = np.flatnonzero(select)
                if len(ix):
                    stations = remote @ direction
                    for i in [ix[np.argmax(stations[ix])], *ix[np.argsort(-oldrank[ix])]]:
                        add(float(stations[i]))
                        if len(distances) >= 7:
                            break
            verts = np.asarray((f.near, f.far)[arm].roof.exterior.coords)[:-1] - origin
            stations = verts @ direction
            widths = verts @ perp
            # Opposite eave corners predict the same hip stop when their two
            # diagonals meet the crest. A partial wing can contribute one corner.
            predicted = stations - abs(widths)
            valid = (predicted > 1.85) & (predicted < length) & (abs(widths) > 1.0)
            ii = np.flatnonzero(valid)
            if len(ii):
                proposals = []
                for k in ii:
                    other = ii[widths[ii] * widths[k] < 0]
                    gap = min(abs(predicted[k] - predicted[other]), default=10.0)
                    proposals.append(
                        (min(gap, 3) - 0.7 * float(np.interp(predicted[k], t, term)), k)
                    )
                for _, k in sorted(proposals)[:2]:
                    add(float(predicted[k]))
            return [origin + v * direction for v in distances]

        ss = stops(s, -u, 0, joint)
        ts = stops(t, u, 1, joint)
        result.extend(np.array([[a, s[0]], [t[0], b]]) for a in ss for b in ts)
    return result


@dataclass
class Pool:
    paths: np.ndarray
    x: np.ndarray
    prior: np.ndarray
    field_vote: float
    flat_pair: float = 0.0


def corner_support(f, arm, axes):
    verts = np.asarray((f.near, f.far)[arm].roof.exterior.coords)[:-1]
    direct = axes[:, 1] - axes[:, 0]
    length = np.linalg.norm(direct, axis=1)
    u = direct / length[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)
    delta = verts[None] - axes[:, 1, None]
    t = np.einsum("nvi,ni->nv", delta, u)
    w = np.einsum("nvi,ni->nv", delta, n)

    # Compare each proposed end to left and right corner diagonals, and to the gable edge.
    def best(side):
        return np.min(np.where(side, abs(t - abs(w)), 20.0), axis=1).clip(0, 20)

    a, b = best(w > 1), best(w < -1)
    return np.column_stack(
        [
            np.minimum(a, b),
            np.maximum(a, b),
            a,
            b,
            np.min(abs(t), axis=1),
            np.min(np.linalg.norm(delta, axis=2), axis=1),
        ]
    )


def enumerate_paths(image, shell, g, lines, item, second=None, obstructions=()):
    peer = geo.previous.footprint(item["eave"])
    if (
        peer is None
        or shell.distance(peer) * g > 0.15
        or shell.intersection(peer).area * g * g > 0.8
    ):
        return None
    f = field.view(image, shell, peer, g, second)
    if f is None:
        return None
    heat, vote = field.predict(f)
    p = parent.choices(image, shell, g, lines, item, obstructions)
    if p is None:
        oldpaths = np.empty((0, 2, 2, 2))
        oldsignal = np.empty((0, 10))
        which = []
    else:
        card, heads = parent.weights()
        val = parent.ratings(p, heads)
        which, prior_scores = parent.select(p, val, card["policy"])
        oldpaths = np.array([np.stack([q.near, q.far]) for q in p.proposals])
        oldsignal = np.column_stack([prior_scores, val, p.x[:, 0], p.x[:, 3:5], p.x[:, -4:-2]])
    suggested = options(f, heat, oldpaths, oldsignal[:, 0])
    paths = list(oldpaths)
    keys = {tuple(np.rint(z.ravel() / 0.055).astype(int)) for z in paths}
    for z in suggested:
        key = tuple(np.rint(z.ravel() / 0.055).astype(int))
        if key not in keys:
            keys.add(key)
            paths.append(z)
    if not paths:
        return None
    paths = np.array(paths)
    about = paths[:, 1, 0]
    dirs = paths[:, 1, 1] - about
    farlen = np.linalg.norm(dirs, axis=1)
    dirs /= farlen[:, None]
    nearlen = np.linalg.norm(paths[:, 0, 1] - paths[:, 0, 0], axis=1)
    prior = np.zeros(len(paths), bool)
    prior[which] = True
    near = np.zeros((len(paths), 10))
    discrepancy = np.full((len(paths), 3), 8.0)
    if len(oldpaths):
        delta = np.linalg.norm(about[:, None] - about[: len(oldpaths)], axis=2)
        angle = 1 - np.clip(dirs @ dirs[: len(oldpaths)].T, -1, 1)
        end = np.abs(farlen[:, None] - farlen[: len(oldpaths)]) + 0.5 * np.abs(
            nearlen[:, None] - nearlen[: len(oldpaths)]
        )
        match = np.argmin(delta + 7 * np.sqrt(np.maximum(angle, 0)) + 0.085 * end, axis=1)
        match[: len(oldpaths)] = np.arange(len(oldpaths))
        ix = np.arange(len(paths))
        near = oldsignal[match]
        discrepancy = np.column_stack([delta[ix, match], angle[ix, match], end[ix, match]])
    sides = []
    for arm, z in enumerate((paths[:, 0, ::-1], paths[:, 1])):
        uniq, idx = np.unique(z.reshape(-1, 4), axis=0, return_inverse=True)
        axes = uniq.reshape(-1, 2, 2)
        optical = axis_features(f, heat, axes)
        geometry = parent.strips.shoulder_widths((shell, peer)[arm], axes, g)
        sides.append(np.column_stack([optical, geometry, corner_support(f, arm, axes)])[idx])
    a, b = sides
    cross = at(f, heat[2], about)
    both = at(f, heat[1], about)
    left = a[:, :24]
    right = b[:, :24]
    x = np.column_stack(
        [
            near,
            discrepancy,
            prior,
            np.arange(len(paths)) < len(oldpaths),
            np.full(len(paths), vote),
            cross,
            both,
            nearlen,
            farlen,
            a,
            b,
            np.minimum(left, right),
            abs(left - right),
            np.full(len(paths), f.resolution),
        ]
    )
    return Pool(
        paths, x.astype("float32"), prior, vote, roof_form.agreement(image, second, shell, peer, g)
    )


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "heads.json").read_bytes())
    if (
        field.trained() is None
        or card["field"] != json.loads((OUT / "field.json").read_bytes())["sha256"]
    ):
        raise ValueError("Field and choice weights differ")
    result = {}
    for name, digest in card["weights"].items():
        file = OUT / (name + ".npz")
        if geo.base.core.parent.whole.sha(file) != digest:
            raise ValueError("Changed finite-path weights")
        with np.load(file, allow_pickle=False) as ar:
            result[name] = dict(ar)
    return result


def score(x, heads=None):
    heads = weights() if heads is None else heads
    tree = geo.base.core
    return np.column_stack(
        [
            tree.prob(heads["match"], x),
            np.clip(tree.parent.endpoint_score(heads["quality"], x), 0, 1),
            np.clip(tree.parent.endpoint_score(heads["support"], x), 0, 1),
            tree.prob(heads["complete"], x),
        ]
    )


def compare(pool, values):
    path = pool.paths
    x = pool.x
    match, quality, support, full = values.T
    far = path[:, 1]
    length = np.linalg.norm(far[:, 1] - far[:, 0], axis=1)
    direction = (far[:, 1] - far[:, 0]) / length[:, None]
    auto = x[:, 0] * np.exp(-0.35 * x[:, 10] - 0.025 * x[:, 12])
    # Agreement about the crossing and about the distant stop are different decisions.
    strength = 0.48 * match + 0.21 * quality + 0.11 * x[:, 15] + 0.1 * x[:, 16] + 0.1 * auto
    utility = 0.23 * match + 0.43 * quality + 0.16 * full + 0.12 * support + 0.06 * auto
    return (
        strength,
        utility,
        (1 - support) * np.minimum(length, 20) / 16,
        direction,
        relative_scores(pool),
    )


def decide(pool, comparison, policy):
    strength, quality, excess, direction, relative = comparison
    merit = quality - policy["cost"] * excess + policy["relative"] * relative
    # Treat close parallel options as alternatives to the same physical junction.
    xy = pool.paths[:, 1, 0]

    def nearby(j, radius):
        return (np.sum((xy - xy[j]) ** 2, axis=1) <= radius**2) & (direction @ direction[j] > 0.94)

    keep = []
    claimed = np.zeros(len(xy), bool)
    for anchor in np.flatnonzero(pool.prior):
        family = nearby(anchor, 2.15) & ~claimed
        candidates = np.flatnonzero(family & (strength >= policy["replaceGate"]))
        best = int(candidates[np.argmax(merit[candidates])]) if len(candidates) else int(anchor)
        if merit[best] < merit[anchor] + policy["margin"]:
            best = int(anchor)
        keep.append((best, int(anchor)))
        claimed |= nearby(anchor, 2.15) | nearby(best, 2.15)
    allow = (
        (strength >= policy["gate"] + policy["flatPenalty"] * pool.flat_pair)
        & (merit >= policy["minimum"])
        & ~claimed
    )
    for _ in range(4):
        idx = np.flatnonzero(allow)
        if not len(idx):
            break
        best = int(idx[np.argmax(merit[idx])])
        keep.append((best, None))
        allow &= ~nearby(best, 2.65)
    return keep


def shortlist(pack, comparison, policy):
    accepted = decide(pack, comparison, policy)
    chosen = [(j, a, False) for j, a in accepted]
    positions = pack.paths[:, 1, 0]
    headings = comparison[3]
    for j, anchor in decide(pack, comparison, dict(policy, gate=0.29, minimum=0.13)):
        if anchor is not None:
            continue
        if any(
            np.linalg.norm(positions[i] - positions[j]) <= 2.65 and headings[i] @ headings[j] > 0.94
            for i, _, _ in chosen
        ):
            continue
        chosen.append((j, None, True))
    return chosen


def find(image, shell, g, lines, adjacent, obstructions=(), second=None):
    """Apply choices to the common source drawing, preserving the owner of each connected end."""
    source, previous = parent.find(image, shell, g, lines, adjacent, obstructions)
    out = [dict(q) for q in source]
    links = [dict(q) for q in previous]
    card = json.loads((OUT / "policy.json").read_bytes())
    if card["headsSha256"] != geo.base.core.parent.whole.sha(OUT / "heads.json"):
        raise ValueError("Calibration differs from fitted paths")
    terminal = json.loads((OUT / "hip-policy.json").read_bytes())
    if terminal["policy"] != geo.base.core.parent.whole.sha(OUT / "policy.json") or terminal[
        "ends"
    ] != geo.base.core.parent.whole.sha(OUT / "hip-ends.npz"):
        raise ValueError("End placement calibration differs from the fitted model")
    mode = "dual" if second is not None else "single"
    for item in adjacent:
        pack = enumerate_paths(image, shell, g, lines, item, second, obstructions)
        if pack is None:
            continue
        comparison = compare(pack, score(pack.x))
        chosen = shortlist(pack, comparison, card[mode])
        peer = geo.previous.footprint(item["eave"])
        context = hip_ends.prepare(image, shell, peer, g) if chosen else None
        for j, anchor, reserve in chosen:
            base = pack.paths[j]
            previous_path = pack.paths[anchor] if anchor is not None else None
            p = hip_ends.resolve(
                base,
                previous_path,
                hip_ends.proposal(context, base),
                terminal[mode]["policy"],
                reserve,
            )
            if p is None or (
                previous_path is not None and np.allclose(p, previous_path, atol=1e-7, rtol=0)
            ):
                continue
            s = (p[0] / g).round(6)
            t = (p[1] / g).round(6)
            if not (
                shell.buffer(0.15 / g).covers(LineString(s))
                and peer.buffer(0.15 / g).covers(LineString(t))
            ):
                continue
            attached = None
            if anchor is not None:
                # Bind to the original emitted line, including its source slot.
                coords = pack.paths[anchor, 1] / g
                attached = next(
                    (
                        k
                        for k, v in enumerate(links)
                        if v["component"] == item["id"]
                        and np.max(np.linalg.norm(np.asarray(v["points"]) - coords, axis=1)) * g
                        < 0.04
                    ),
                    None,
                )
                if attached is None:
                    continue
                slot = links[attached]["incomingSlot"]
                end = links[attached]["incomingEnd"]
            else:
                top, agreement = geo.nearest(p[0], geo.base.paths(out, g))
                slot = top if top is not None and agreement[1] < 0.58 else None
                end = (
                    int(np.argmin(np.linalg.norm(np.asarray(out[slot]["points"]) - s[1], axis=1)))
                    if slot is not None
                    else 1
                )
            if slot is not None:
                ends = s.copy() if end == 1 else s[::-1].copy()
                shared = [
                    v for k, v in enumerate(links) if k != attached and v["incomingSlot"] == slot
                ]
                if any(
                    v["incomingEnd"] == end
                    and np.linalg.norm(np.asarray(v["points"][0]) - s[1]) * g > 0.22
                    for v in shared
                ):
                    continue
                if any(v["incomingEnd"] != end for v in shared):
                    ends[1 - end] = out[slot]["points"][1 - end]
                if not shell.buffer(0.15 / g).covers(LineString(ends)):
                    continue
                out[slot] = dict(out[slot], points=ends.tolist())
            else:
                slot = len(out)
                out.append(
                    dict(
                        kind="ridge",
                        points=s.tolist(),
                        source="joined-gable-field",
                        score=float(comparison[0][j]),
                    )
                )
            link = dict(
                kind="ridge",
                source="joined-gable-field",
                component=item["id"],
                incomingSlot=slot,
                incomingEnd=end,
                sourcePoints=(
                    np.asarray(out[slot]["points"])
                    if end == 1
                    else np.asarray(out[slot]["points"])[::-1]
                ).tolist(),
                points=t.tolist(),
                matchedPeerSlot=geo.nearest(
                    p[1], geo.base.paths(item.get("independentRidges", []), g)
                )[0],
                decision="joined-roof-geometry",
                confidence=round(float(comparison[0][j]), 6),
            )
            if attached is None:
                links.append(link)
            else:
                links[attached] = link
    return out, links


def rivals(pool):
    paths = pool.paths
    x = pool.x
    # The same incumbent is used for all nearby endpoint and bearing alternatives.
    # Taking one reference per lane makes pairwise differences meaningful at inference.
    wall = paths[:, 1, 0]
    delta = paths[:, 1, 1] - wall
    directions = delta / np.linalg.norm(delta, axis=1)[:, None]
    original = np.flatnonzero(x[:, 14] > 0.5)
    if not len(original):
        original = np.arange(len(paths))
    order = original[np.argsort(-(2 * pool.prior[original] + x[original, 0]), kind="stable")]
    fixed = np.full(len(x), -1, int)
    for j in order:
        if fixed[j] >= 0:
            continue
        same = (np.linalg.norm(wall - wall[j], axis=1) < 2.15) & (directions @ directions[j] > 0.95)
        fixed[(fixed < 0) & same] = j
    unused = np.flatnonzero(fixed < 0)
    fixed[unused] = unused
    return fixed


def differences(pool, ref):
    x = pool.x
    # Keep raw terminal evidence as well as its change compared with the incumbent.
    return np.column_stack(
        [
            x - x[ref],
            x[:, [0, 10, 12, 15, 16, 17, 18, 19]],
            x[ref][:, [0, 10, 12, 15, 16, 17, 18, 19]],
        ]
    ).astype("float32")


@lru_cache(maxsize=1)
def rival_weights():
    path = OUT / "rivals.npz"
    if (
        geo.base.core.parent.whole.sha(path)
        != json.loads((OUT / "rivals.json").read_bytes())["sha256"]
    ):
        raise ValueError("Changed relative ridge weights")
    with np.load(path, allow_pickle=False) as a:
        return dict(a)


def relative_scores(pool):
    ref = rivals(pool)
    head = rival_weights()
    value = geo.base.core.parent.endpoint_score(head, differences(pool, ref))
    return (value - value[ref]).clip(-1, 1)

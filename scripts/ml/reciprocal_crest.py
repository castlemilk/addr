"""Require independent traces from both adjoining buildings before changing a finite ridge."""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString

from . import joined_gable as base

geo = base.geo
OUT = base.OUT / "reciprocal"


@dataclass
class Choices:
    paths: np.ndarray
    x: np.ndarray
    incumbent: np.ndarray


def lanes(pack):
    scores = base.score(pack.x)
    strength, quality, excess, _, relative = base.compare(pack, scores)
    ranks = np.column_stack(
        [
            strength,
            quality,
            excess,
            relative,
            scores,
            pack.x[:, [0, 3, 4, 10, 12, 14, 15, 16, 17]],
            pack.prior,
        ]
    )
    merit = quality - 0.35 * excess + 0.8 * relative
    lanes = list(np.flatnonzero(pack.prior))
    # A weaker parallel contact or a different finite end can be confirmed from the opposite roof.
    for pref in (merit, strength, 0.5 * strength + 0.5 * scores[:, 3], pack.x[:, 16]):
        selected = 0
        for idx in np.argsort(-pref, kind="stable"):
            if selected >= 7:
                break
            p = pack.paths[idx]
            if lanes and np.any(
                np.max(np.linalg.norm(pack.paths[lanes] - p, axis=3), axis=(1, 2)) < 0.58
            ):
                continue
            lanes.append(int(idx))
            selected += 1
    ix = np.array(lanes, int)
    return pack.paths[ix], ranks[ix], pack.prior[ix]


def projected_lengths(path, joint, direction):
    return np.array([(joint - path[0, 0]) @ direction, (path[1, 1] - joint) @ direction])


def proposals(left, right):
    if left is None:
        return None
    f, a, prior = lanes(left)
    if right is None:
        rev = np.empty((0, 2, 2, 2))
        b = np.empty((0, a.shape[1]))
    else:
        p, b, _ = lanes(right)
        rev = p[:, ::-1, ::-1]
    paths = []
    feats = []
    originals = []
    for i, p in enumerate(f):
        near, far = p
        u = geo.unit(far[1] - far[0])
        n = geo.normal(u)
        joint = far[0]

        plen = projected_lengths(p, joint, u)
        if len(rev):
            rd = rev[:, 1, 1] - rev[:, 1, 0]
            cos = rd @ u / np.maximum(np.linalg.norm(rd, axis=1), 0.001)
            delta = rev[:, 1, 0] - joint
            valid = (cos > 0.978) & (np.linalg.norm(delta, axis=1) < 1.45)
            inds = np.flatnonzero(valid)
            # Retain both the most closely aligned trace and the strongest independent roof evidence.
            ix = np.array([], int)
            if len(inds):
                distance = (
                    abs(delta @ n)
                    + 3 * np.sqrt(np.maximum(0, 1 - cos))
                    + 0.025 * np.linalg.norm(rev[:, 1, 1] - p[1, 1], axis=1)
                )
                nearest = inds[np.argsort(distance[inds])[:3]]
                ranked = inds[np.argsort(-(b[inds, 0] + b[inds, 1] - 0.22 * distance[inds]))[:3]]
                ix = np.unique(np.r_[nearest, ranked])
        else:
            ix = np.array([], int)
        if not len(ix) and not prior[i]:
            continue
        for j in ix if len(ix) else [-1]:
            q = rev[j] if j >= 0 else p
            qsig = b[j] if j >= 0 else np.zeros(a.shape[1])
            qlen = projected_lengths(q, joint, u)
            if min(qlen) < 1.6:
                continue
            delta = q - p
            agreement = np.r_[
                float(j >= 0),
                np.linalg.norm(delta[1, 0]),
                (delta[1, 0] @ n),
                np.max(abs(delta @ n)),
                qlen - plen,
                plen,
                qlen,
            ]
            # Every newly placed endpoint has finite support from each building's trace.
            common = np.minimum(plen, qlen)
            z = np.array([[near[1] - common[0] * u, near[1]], [joint, joint + common[1] * u]])

            options = []
            if prior[i] and (j == ix[0] if len(ix) else True):
                options.append((p, [1.0, 0.0], True))
            if j >= 0:
                options.append((z, [0.0, 0.0], False))
                # A consensus centre projects back to the common edge and is later checked against both outlines.
                if np.linalg.norm(q[1, 0] - joint) < 0.85:
                    mid = (p + q) * 0.5
                    v = geo.unit(mid[1, 1] - mid[1, 0])
                    c = (mid[0, 1] + mid[1, 0]) * 0.5
                    blended = np.array([[c - common[0] * v, c], [c, c + common[1] * v]])
                    options.append((blended, [0.0, 1.0], False))
            for path, flags, is_old in options:
                paths.append(path)
                feats.append(
                    np.r_[
                        a[i],
                        qsig,
                        np.minimum(a[i, :8], qsig[:8]),
                        abs(a[i, :8] - qsig[:8]),
                        agreement,
                        flags,
                        left.flat_pair,
                    ]
                )
                originals.append(is_old)
    if not paths:
        return None
    return Choices(np.array(paths), np.array(feats, "float32"), np.array(originals))


@lru_cache(maxsize=1)
def fitted():
    card = json.loads((OUT / "weights.json").read_bytes())
    result = {}
    for name, digest in card["files"].items():
        path = OUT / (name + ".npz")
        if geo.base.core.parent.whole.sha(path) != digest:
            raise ValueError("Changed reciprocal weights")
        with np.load(path, allow_pickle=False) as a:
            result[name] = dict(a)
    return result


def rates(pool):
    w = fitted()
    x = pool.x
    return np.column_stack(
        [
            geo.base.core.prob(w["match"], x),
            geo.base.core.parent.endpoint_score(w["utility"], x),
            geo.base.core.parent.endpoint_score(w["excess"], x),
        ]
    )


def select(pool, ratings, policy):
    xy = pool.paths[:, 1, 0]
    d = pool.paths[:, 1, 1] - xy
    direction = d / np.linalg.norm(d, axis=1)[:, None]
    merit = ratings[:, 1] - policy["cost"] * ratings[:, 2]
    claimed = np.zeros(len(xy), bool)
    selected = []

    def family(j):
        return (np.linalg.norm(xy - xy[j], axis=1) < 2.3) & (direction @ direction[j] > 0.95)

    for j in np.flatnonzero(pool.incumbent):
        family_ = family(j)
        length = np.linalg.norm(d, axis=1)
        allowed = (
            family_
            & ~pool.incumbent
            & (ratings[:, 0] >= policy["replace"])
            & (length <= length[j] + policy["extension"])
        )
        ids = np.flatnonzero(allowed)
        best = int(ids[merit[ids].argmax()]) if len(ids) else int(j)
        if merit[best] <= merit[j] + policy["margin"]:
            best = int(j)
        selected.append((best, int(j)))
        claimed |= family_ | family(best)
    allow = (
        (~claimed)
        & (~pool.incumbent)
        & (ratings[:, 0] >= policy["gate"] + policy["flatPenalty"] * pool.x[:, -1])
        & (merit >= policy["minimum"])
    )
    for _ in range(4):
        ids = np.flatnonzero(allow)
        if not len(ids):
            break
        k = int(ids[merit[ids].argmax()])
        selected.append((k, None))
        allow &= ~family(k)
    return selected


def find(image, shell, g, lines, adjacent, obstructions=(), second=None):
    source, old = base.parent.find(image, shell, g, lines, adjacent, obstructions)
    source = [dict(v) for v in source]
    links = [dict(v) for v in old]
    policy = json.loads((OUT / "operating-point.json").read_bytes())
    for item in adjacent:
        peer = geo.previous.footprint(item["eave"])
        if peer is None:
            continue
        forward = base.enumerate_paths(image, shell, g, lines, item, second, obstructions)
        if forward is None:
            continue
        mirrored = dict(
            id="source",
            eave=dict(
                ring=np.asarray(shell.exterior.coords).tolist(),
                holes=[np.asarray(h.coords).tolist() for h in shell.interiors],
            ),
            independentRidges=lines,
        )
        reverse = base.enumerate_paths(
            image, peer, g, item.get("independentRidges", []), mirrored, second
        )
        pool = proposals(forward, reverse)
        if pool is None:
            continue
        val = rates(pool)
        for j, idx in select(pool, val, policy["policy"]):
            if idx == j:
                continue
            s, t = (pool.paths[j] / g).round(6)
            if not shell.buffer(0.15 / g).covers(LineString(s)) or not peer.buffer(0.15 / g).covers(
                LineString(t)
            ):
                continue
            oldslot = None
            if idx is not None:
                before = pool.paths[idx, 1] / g
                oldslot = next(
                    (
                        k
                        for k, v in enumerate(links)
                        if v["component"] == item["id"]
                        and np.linalg.norm(np.array(v["points"]) - before, axis=1).max() * g < 0.05
                    ),
                    None,
                )
                if oldslot is None:
                    continue
                slot, end = links[oldslot]["incomingSlot"], links[oldslot]["incomingEnd"]
            else:
                slot, match = geo.nearest(s * g, geo.base.paths(source, g))
                if slot is not None and match[1] > 0.58:
                    slot = None
                end = (
                    int(
                        np.argmin(np.linalg.norm(np.asarray(source[slot]["points"]) - s[1], axis=1))
                    )
                    if slot is not None
                    else 1
                )
            if slot is None:
                slot = len(source)
                source.append(
                    dict(
                        kind="ridge",
                        points=s.tolist(),
                        source="reciprocal-crest",
                        score=float(val[j, 0]),
                    )
                )
            else:
                endpoints = s.copy() if end == 1 else s[::-1].copy()
                dependent = [
                    v for k, v in enumerate(links) if k != oldslot and v["incomingSlot"] == slot
                ]
                if any(
                    v["incomingEnd"] == end
                    and np.linalg.norm(np.asarray(v["points"][0]) - s[1]) * g > 0.22
                    for v in dependent
                ):
                    continue
                if any(v["incomingEnd"] != end for v in dependent):
                    endpoints[1 - end] = source[slot]["points"][1 - end]
                if not shell.buffer(0.15 / g).covers(LineString(endpoints)):
                    continue
                source[slot] = dict(source[slot], points=endpoints.tolist())
            link = dict(
                kind="ridge",
                source="reciprocal-crest",
                component=item["id"],
                incomingSlot=slot,
                incomingEnd=end,
                sourcePoints=(
                    np.array(source[slot]["points"])
                    if end == 1
                    else np.array(source[slot]["points"])[::-1]
                ).tolist(),
                points=t.tolist(),
                matchedPeerSlot=geo.nearest(
                    t * g, geo.base.paths(item.get("independentRidges", []), g)
                )[0],
                confidence=float(val[j, 0]),
                decision="two-direction-agreement",
            )
            if oldslot is None:
                links.append(link)
            else:
                links[oldslot] = link
    return source, links

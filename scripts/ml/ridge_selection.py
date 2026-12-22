"""Choose a finite cross-roof crest from its competing continuations or leave that crossing empty."""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString

from . import boundary_ridges as base
from . import ridge_choice_field as field
from . import ridge_pair_strips as strips

OUT = field.OUT


@dataclass
class Choices:
    proposals: list
    x: np.ndarray
    group: np.ndarray
    context: np.ndarray


def families(paths, ranks):
    """Alternative endpoints on the same bearing share a decision. Separate parallel crests can coexist."""
    direction = paths[:, 3] - paths[:, 2]
    direction /= np.maximum(0.01, np.linalg.norm(direction, axis=1))[:, None]
    wall = (paths[:, 1] + paths[:, 2]) * 0.5
    delta = wall[:, None] - wall[None]
    # Center differences along a shared wall distinguish parallel crossings.
    close = (np.linalg.norm(delta, axis=2) <= 1.45) & (direction @ direction.T > 0.955)
    groups = np.full(len(paths), -1, int)
    count = 0
    for j in np.argsort(-ranks, kind="stable"):
        if groups[j] < 0:
            groups[(groups < 0) & close[j]] = count
            count += 1
    return groups


def choices(image, shell, g, lines, item, obstructions=(), map_input=None, with_strips=True):
    peer = base.previous.footprint(item["eave"])
    if (
        peer is None
        or shell.distance(peer) * g > 0.15
        or shell.intersection(peer).area * g * g > 0.8
    ):
        return None
    peer_lines = item.get("independentRidges", [])
    source = dict(
        id="source",
        eave=dict(
            ring=list(shell.exterior.coords), holes=[list(h.coords) for h in shell.interiors]
        ),
        independentRidges=lines,
    )

    def one(a, local, other):
        previous = base.previous.find(image, a, g, local, [other], obstructions)
        return base.proposals(image, a, g, local, other, previous)

    forward = one(shell, lines, item)
    reverse = one(peer, peer_lines, source)
    proposals, ranks = base.reconcile(
        forward,
        base.confidence(base.scores(forward)),
        reverse,
        base.confidence(base.scores(reverse)),
        base.base.paths(lines, g),
    )
    if not proposals:
        return None
    # Keep a single representative when both directions produce the very same finite drawing.
    keys = {}
    for i, p in enumerate(proposals):
        key = tuple(np.rint(np.r_[p.near.ravel(), p.far.ravel()] / 0.035).astype(int))
        if key not in keys or ranks[i] > ranks[keys[key]]:
            keys[key] = i
    kept = list(keys.values())
    pool = [proposals[i] for i in kept]
    rank = ranks[kept]
    paths = np.stack([np.concatenate([p.near, p.far]) for p in pool])
    groups = families(paths, rank)
    if map_input is None:
        frame = field.view(image, shell, peer, g)
        heat = field.predict([frame])[0]
    else:
        frame, heat = map_input
    local = [base.base.paths(lines, g), base.base.paths(peer_lines, g)]
    scans = []
    obs = []
    for arm, axes in enumerate((paths[:, [1, 0]], paths[:, 2:])):
        unique, ids = np.unique(axes.reshape(-1, 4), axis=0, return_inverse=True)
        tracks = unique.reshape(-1, 2, 2)
        scans.append(field.scan(frame, heat, tracks, g)[ids])
        ev = [base.nearest(p, local[arm])[1] for p in tracks]
        obs.append(np.stack(ev)[ids])
    left, right = scans
    lengths = np.stack(
        [
            np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1),
            np.linalg.norm(paths[:, 3] - paths[:, 2], axis=1),
        ],
        axis=1,
    )
    signals = np.stack([p.features for p in pool])
    # Optical terrain, matched strokes, and the two independent original detector votes.
    optical = signals[:, -9:]
    flags = np.array([[p.source_slot is not None, p.peer_slot is not None, p.origin] for p in pool])
    direct = np.column_stack(
        [rank, lengths, flags, *obs, optical, left, right, np.minimum(left[:, :40], right[:, :40])]
    )
    glass = np.column_stack(
        [
            rank,
            flags[:, :2],
            optical[:, 0],
            optical[:, -2:].min(1),
            optical[:, -2:].max(1),
            left[:, [0, 1, 5, 10, 15, 20, 21, 25, 30, 35]],
            right[:, [0, 1, 5, 10, 15, 20, 21, 25, 30, 35]],
            np.minimum(left[:, [0, 20, 21]], right[:, [0, 20, 21]]),
            obs[0][:, [0, 1, 5]],
            obs[1][:, [0, 1, 5]],
        ]
    )
    cortex = []
    rel = np.zeros((len(pool), 9), "float32")
    for h in range(groups.max() + 1):
        ix = np.flatnonzero(groups == h)
        v = glass[ix]
        strengths = np.column_stack(
            [rank[ix], left[ix, 0], right[ix, 0], left[ix, 20], right[ix, 20], lengths[ix]]
        )
        rel[ix] = np.column_stack(
            [strengths - strengths.max(0), lengths[ix] / np.maximum(0.1, lengths[ix].max(0))]
        )
        cortex.append(
            np.r_[
                v.max(0),
                np.median(v, axis=0),
                v[np.argmax(v[:, 0])],
                len(v),
                len(pool),
                lengths[ix].max(0),
                lengths[ix].min(0),
                shell.area * g * g,
                peer.area * g * g,
            ]
        )
    x = np.column_stack([direct, rel]).astype("float32")
    context = np.asarray(cortex, "float32")
    if with_strips:
        x, context = strips.enrich(
            image, paths.reshape(-1, 2, 2, 2), g, shell, peer, x, groups, context
        )
    return Choices(pool, x, groups, context)


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "selection.json").read_bytes())
    if card["field"] != json.loads((OUT / "field.json").read_bytes())["weights"]:
        raise ValueError("Selection and image model were fitted against different weights")
    if card["strips"] != json.loads((OUT / "strips.json").read_bytes())["weights"]:
        raise ValueError("Selection and native strip model differ")
    heads = {}
    for name, digest in card["weights"].items():
        file = OUT / (name + ".npz")
        if base.base.core.parent.whole.sha(file) != digest:
            raise ValueError("Changed ridge selection weights")
        with np.load(file, allow_pickle=False) as ar:
            heads[name] = dict(ar)
    return card, heads


def ratings(pack, heads):
    classify = base.base.core.prob
    linear = base.base.core.parent.endpoint_score
    gate = classify(heads["crossing"], pack.context)[pack.group]
    correct = classify(heads["match"], pack.x)
    finite = np.clip(linear(heads["finite"], pack.x), 0, 1)
    unsupported = np.clip(linear(heads["unsupported"], pack.x), 0, 1)
    return np.column_stack([gate, correct, finite, unsupported])


def select(pack, values, policy):
    gate, correct, finite, extra = values.T
    length = pack.x[:, 2]
    # Distinguish whether a crest exists from which of its possible ends is supported.
    old = pack.x[:, 0]
    visual = pack.x[:, -4]
    endpoint = pack.x[:, -3]
    learned = 0.43 * gate + 0.32 * correct + 0.13 * visual + 0.12 * old
    retention = policy["retention"]
    if policy.get("nativeVote"):
        # Strong evidence in the aligned pixels can recover a weak earlier vote.
        # Where a dark step resembles a ridge, the earlier physical relief still matters.
        retention = retention * np.clip((0.85 - visual) / 0.50, 0.15, 1.0)
    acceptance = old * retention + (1 - retention) * learned
    quality = (
        0.36 * correct
        + 0.32 * finite
        + 0.11 * endpoint
        + 0.13 * old
        + 0.08 * np.minimum(length, 16) / 16
        - policy["cost"] * extra * np.minimum(length, 18) / 16
    )
    kept = []
    threshold = policy["gate"] + policy.get("unanchoredOffset", 0) * (
        (pack.x[:, 3] < 0.5) | (pack.x[:, 4] < 0.5)
    )
    for family in range(len(pack.context)):
        ix = np.flatnonzero(pack.group == family)
        allowed = ix[(acceptance[ix] >= threshold[ix]) & (quality[ix] >= policy["minimum"])]
        if len(allowed):
            j = int(allowed[np.argmax(quality[allowed])])
            kept.append(j)
    # Resolve neighbouring groups that voted for the same finite crest.
    chosen = []
    for j in sorted(kept, key=lambda v: -quality[v]):
        if not any(base.similar(pack.proposals[j], pack.proposals[k]) for k in chosen):
            chosen.append(j)
    return chosen, acceptance


def find(image, shell, g, lines, adjacent, obstructions=()):
    result = [dict(q) for q in lines]
    joins = []
    inferred = {}
    attached = {}
    for item in adjacent:
        pack = choices(image, shell, g, lines, item, obstructions)
        if pack is None:
            continue
        card, heads = weights()
        picks, confidence = select(pack, ratings(pack, heads), card["policy"])
        for i in picks:
            p = pack.proposals[i]
            ends = (p.near / g).round(6)
            far = (p.far / g).round(6)
            slot, end = p.source_slot, p.source_end
            if slot is None:
                for owner, axis in inferred.items():
                    if (
                        min(
                            np.linalg.norm(axis - ends, axis=1).max(),
                            np.linalg.norm(axis[::-1] - ends, axis=1).max(),
                        )
                        * g
                        < 0.25
                    ):
                        slot = owner
                        end = int(np.linalg.norm(axis - ends[1], axis=1).argmin())
                        break
                else:
                    slot = len(result)
                    end = 1
                    inferred[slot] = ends
                    result.append(
                        dict(
                            kind="ridge",
                            points=ends.tolist(),
                            source="selected-boundary-crest",
                            score=float(confidence[i]),
                        )
                    )
            else:
                if (slot, end) in attached and np.linalg.norm(
                    attached[slot, end] - ends[1]
                ) * g > 0.25:
                    continue
                points = ends.copy() if end == 1 else ends[::-1].copy()
                if (slot, 1 - end) in attached:
                    points[1 - end] = attached[slot, 1 - end]
                if not shell.buffer(0.15 / g).covers(LineString(points)):
                    continue
                result[slot] = dict(result[slot], points=points.tolist())
            attached[slot, end] = ends[1]
            joins.append(
                dict(
                    kind="ridge",
                    source="selected-boundary-crest",
                    component=item["id"],
                    incomingSlot=slot,
                    incomingEnd=end,
                    sourcePoints=ends.tolist(),
                    points=far.tolist(),
                    matchedPeerSlot=p.peer_slot,
                    decision="finite-crest-selection",
                    confidence=round(float(confidence[i]), 6),
                )
            )
    return result, joins

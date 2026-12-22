"""Compare a valley with its near-duplicate and a crossing roof fold as one local drawing."""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point

from . import vicmap_junction_ends as junction
from . import vicmap_junction_folds as graph
from .training import draw_vicmap_junction_ends as old_head
from .training.train_vicmap_long_folds import endpoint_score

KINDS = junction.KINDS
VALLEY = "valley"


@dataclass
class Conflict:
    proposal: dict
    duplicate: int
    cross: int
    node: np.ndarray


@dataclass
class Drawing:
    action: str
    valley: np.ndarray
    cross: np.ndarray


def path(line):
    return np.asarray(line["points"], float)


def length(p, g):
    return float(np.linalg.norm(p[1] - p[0]) * g)


def unit(p):
    v = p[1] - p[0]
    return v / max(np.linalg.norm(v), 1.0e-9)


def conflicts(base, proposals, g):
    """Find a same-valley overlap and one distinct interior crossing in the current graph."""
    result = []
    existing = [path(v) for v in base]
    for candidate in proposals:
        if candidate["kind"] != VALLEY or len(candidate["points"]) != 2:
            continue
        p = path(candidate)
        if length(p, g) < 1.5:
            continue
        implicated = [i for i, z in enumerate(existing) if len(z) == 2 and graph.conflicts(p, z, g)]
        if len(implicated) != 2:
            continue
        dup = [
            i
            for i in implicated
            if base[i]["kind"] == VALLEY
            and abs(unit(p) @ unit(existing[i])) > 0.94
            and graph.support.overlaps(p, existing[i], 0.48 / g)
        ]
        if len(dup) != 1:
            continue
        peer = next(i for i in implicated if i != dup[0])
        if base[peer]["kind"] not in ("ridge", "hip"):
            continue
        node = junction.crossing(p, existing[peer], g)
        if node is not None:
            result.append(Conflict(candidate, dup[0], peer, np.asarray(node)))
    return result


def surviving_arms(p, node, g):
    n = length(p, g)
    return [
        np.array([node, end]) for end in p if np.linalg.norm(end - node) * g >= max(1.05, 0.34 * n)
    ]


def preserves_ridge(old, new, neighbors, g):
    """A crossed fold can lose an overrun, but never sever an existing attached roof line."""
    before, after = LineString(old), LineString(new)
    for line in neighbors:
        for xy in (line[0], line[-1]):
            point = Point(xy)
            if before.distance(point) * g < 0.22 and after.distance(point) * g > 0.24:
                return False
    return True


def layouts(frame, base, event):
    original = path(event.proposal)
    old_cross = path(base[event.cross])
    node = event.node
    sides = [path(z) for j, z in enumerate(base) if j not in (event.cross, event.duplicate)]
    v_arms = surviving_arms(original, node, frame.g)
    c_arms = [
        p
        for p in surviving_arms(old_cross, node, frame.g)
        if preserves_ridge(old_cross, p, sides, frame.g)
    ]
    choices = [Drawing("valley ends", p, old_cross) for p in v_arms]
    choices.extend(Drawing("crossing fold ends", original, p) for p in c_arms)
    # A two-arm elbow alone cannot explain an interior junction between three roof faces.
    if any(np.linalg.norm(z - node, axis=1).min() * frame.g <= 0.30 for z in sides):
        choices.extend(Drawing("both end", a, b) for a in v_arms for b in c_arms)
    result = []
    for pair in choices:
        if graph.conflicts(pair.valley, pair.cross, frame.g) or any(
            graph.conflicts(pair.valley, o, frame.g) for o in sides
        ):
            continue
        if junction.sample(frame.eave, np.linspace(*pair.valley, 21)[None]).min() < -0.35:
            continue
        result.append(pair)
    return result


def shape(a, b, g):
    u, v = unit(a), unit(b)
    offset = (b - a[0]) @ u * g
    side = (b - a[0]) @ (u[::-1] * [-1, 1]) * g
    return [
        length(a, g),
        length(b, g),
        abs(u @ v),
        abs(side.mean()),
        abs(side).max(),
        offset.max() - offset.min(),
        min(np.linalg.norm(x - y) * g for x in a for y in b),
    ]


class Evidence(junction.Photo):
    def __init__(self, im, roof, g):
        super().__init__(im, roof, g)
        ring = roof.simplify(0.19 / g).exterior
        xy = np.asarray(ring.coords)[:-1]
        before = xy - np.roll(xy, 1, axis=0)
        after = np.roll(xy, -1, axis=0) - xy
        turn = (before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]) * (
            1 if ring.is_ccw else -1
        )
        self.notches = xy[
            turn < -0.20 * np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
        ]
        self.strip_cache = {}

    def descriptors(self, paths):
        keys = [tuple(p.ravel()) for p in paths]
        missing = list(dict.fromkeys(k for k in keys if k not in self.strip_cache))
        if missing:
            segments = np.array(missing).reshape(-1, 2, 2)
            strips = self.strips(segments)
            for key, p, feat in zip(missing, segments, strips, strict=True):
                near = (
                    min(np.linalg.norm(end - self.notches, axis=1).min() * self.g for end in p)
                    if len(self.notches)
                    else 30.0
                )
                self.strip_cache[key] = np.r_[feat, near]
        return np.array([self.strip_cache[k] for k in keys])


def alternatives(frame, base, events):
    """Features describe whole options. Input and incumbent scores need no test annotation."""
    rows = [(e, a) for e in events for a in layouts(frame, base, e)]
    if not rows:
        return [], np.empty((0, 0))
    seen = {}
    for e, _ in rows:
        seen[id(e)] = e
    unique = list(seen.values())
    pairs = [[path(e.proposal), path(base[e.cross])] for e in unique]
    types = [[KINDS.index(VALLEY), KINDS.index(base[e.cross]["kind"])] for e in unique]
    arms = frame.describe(pairs, [e.node for e in unique], types)
    logits = junction.probabilities(arms, old_head.weights())
    by_id = {id(e): scores for e, scores in zip(unique, logits, strict=True)}
    x = []
    # Absolute optical evidence and differences for the two competing valley traces and each arm.
    cols = [
        0,
        1,
        2,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        14,
        16,
        17,
        19,
        21,
        22,
        24,
        26,
        27,
        29,
        31,
        32,
        34,
        36,
        37,
        39,
        41,
        42,
        44,
        46,
        47,
        48,
        49,
        50,
        51,
        -1,
    ]
    frame.descriptors(
        [
            p
            for e, a in rows
            for p in (
                path(e.proposal),
                path(base[e.duplicate]),
                path(base[e.cross]),
                a.valley,
                a.cross,
            )
        ]
    )
    for e, a in rows:
        raw, duplicate, cross = path(e.proposal), path(base[e.duplicate]), path(base[e.cross])
        cand, inc, peer, val, newpeer = frame.descriptors(
            [raw, duplicate, cross, a.valley, a.cross]
        )[:, cols]
        probs = by_id[id(e)]
        masks = []
        for j, (p, q) in enumerate(((raw, a.valley), (cross, a.cross))):
            keep = [any(np.linalg.norm(end - point) * frame.g < 0.04 for point in q) for end in p]
            s = probs[j * 2 : j * 2 + 2]
            masks.extend(
                [min(s[keep]), max(s[keep]), max(s[~np.array(keep)], default=0.0), sum(keep)]
            )
        portions = [
            length(a.valley, frame.g) / length(raw, frame.g),
            length(a.cross, frame.g) / length(cross, frame.g),
        ]
        geom = [
            *shape(raw, duplicate, frame.g),
            *shape(a.valley, duplicate, frame.g),
            abs(unit(raw) @ unit(cross)),
            np.linalg.norm(raw - e.node, axis=1).min() * frame.g,
            np.linalg.norm(cross - e.node, axis=1).min() * frame.g,
            *portions,
            int(base[e.cross]["kind"] == "ridge"),
            *masks,
        ]
        x.append(np.r_[geom, cand, inc, peer, val - inc, newpeer - peer, val, newpeer])
    return rows, np.asarray(x, dtype="float32")


def propose(frame, base, proposals, weights):
    rows, x = alternatives(frame, base, conflicts(base, proposals, frame.g))
    if not rows:
        return []
    score = endpoint_score(weights, x)
    return sorted(
        [(float(v), e, a) for v, (e, a) in zip(score, rows, strict=True)],
        key=lambda q: q[0],
        reverse=True,
    )


def draw(frame, base, ranked, option):
    lines = list(base)
    used = set()
    edits = []
    for merit, e, a in ranked:
        if merit < option["margin"] or e.duplicate in used or e.cross in used:
            continue
        if (
            e.proposal.get("score", 0) < option["optical"]
            or e.proposal.get("level") not in option["levels"]
        ):
            continue
        if option["preserve"] and a.action != "valley ends":
            continue
        if any(
            graph.conflicts(a.valley, path(o), frame.g)
            for j, o in enumerate(lines)
            if j not in (e.duplicate, e.cross)
        ):
            continue
        new_valley = dict(
            e.proposal, points=a.valley.round(5).tolist(), source="learned valley conflict repair"
        )
        new_cross = lines[e.cross]
        if a.action != "valley ends":
            if not preserves_ridge(
                path(new_cross),
                a.cross,
                [path(o) for j, o in enumerate(lines) if j not in (e.duplicate, e.cross)],
                frame.g,
            ):
                continue
            new_cross = dict(new_cross, points=a.cross.round(5).tolist())
        # Validate after rounding in the same coordinates consumed by the scene and grading code.
        if graph.conflicts(path(new_valley), path(new_cross), frame.g):
            continue
        edits.append(
            dict(
                action=a.action,
                score=round(merit, 5),
                proposal=e.proposal,
                duplicateIndex=e.duplicate,
                crossIndex=e.cross,
                duplicate=lines[e.duplicate],
                crossBefore=lines[e.cross],
                crossAfter=new_cross,
                valley=new_valley,
                node=e.node.round(5).tolist(),
            )
        )
        lines[e.duplicate] = new_valley
        lines[e.cross] = new_cross
        used.update([e.duplicate, e.cross])
    return lines, edits

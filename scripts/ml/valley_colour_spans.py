"""Recover the supported run of a valley and fit one straight line between its two junctions."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely import covers, linestrings

from . import colour_edge_junctions as previous
from . import wing_crease_agreement as agreement
from . import wing_crease_fit as optical
from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import units
from .roof_shape_model import estimates

MODEL = Path(__file__).parent / "data/fold-model/valley-colour-spans-v1"


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Unexpected valley span checkpoint")
    with np.load(path, allow_pickle=False) as f:
        return card, {
            head: {k.split("/", 1)[1]: f[k] for k in f if k.startswith(head + "/")}
            for head in ("fit", "branch")
        }


def canonical(path):
    path = np.asarray(path, dtype=float)
    return path if tuple(path[0]) <= tuple(path[1]) else path[::-1]


def ordered(paths, seed):
    delta = np.linalg.norm(paths - seed, axis=2).sum(1)
    backwards = np.linalg.norm(paths[:, ::-1] - seed, axis=2).sum(1) < delta
    return np.where(backwards[:, None, None], paths[:, ::-1], paths)


def section_signal(reader, q):
    """Measure two colour flanks, edge centring, and support before and beyond both ends."""
    u = units(q[:, 1] - q[:, 0])
    n = u[:, ::-1] * [-1, 1]
    length = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)[:, None]
    core = np.linspace(0.04, 0.96, 17)[None] * length
    t = np.column_stack(
        [np.broadcast_to([-0.60, -0.30, -0.10], (len(q), 3)), core, length + [0.10, 0.30, 0.60]]
    )
    offsets = np.array([-0.60, -0.36, -0.19, -0.085, 0, 0.085, 0.19, 0.36, 0.60])
    stations = q[:, :1] + u[:, None] * t[:, :, None]
    rgb = optical.sample(
        reader, stations[:, :, None] + n[:, None, None] * offsets[None, None, :, None]
    )
    diff = rgb[:, :, 7] - rgb[:, :, 1]
    normal = units(np.median(diff[:, 3:-3], axis=1))
    levels = (rgb * normal[:, None, None]).sum(-1)
    centre = levels[:, :, 6] - levels[:, :, 2]
    noise = (abs(levels[:, :, 2] - levels[:, :, 0]) + abs(levels[:, :, 8] - levels[:, :, 6])) / 2
    gradient = np.diff(levels, axis=2) / np.diff(offsets)
    pos = ((offsets[1:] + offsets[:-1]) / 2)[gradient.argmax(2)]
    support = centre - noise
    inside = support[:, 3:-3]

    def end_evidence(run, position, colours):
        pre = colours[:, :3].mean(1)
        post = colours[:, 3:6].mean(1)
        jump = np.linalg.norm(post - pre, axis=-1)
        return np.column_stack(
            [
                np.median(run[:, 3:7], 1),
                np.median(run[:, 3:7], 1) - np.median(run[:, :3], 1),
                np.median(abs(position[:, 3:7]), 1),
                jump.min(1),
                jump.max(1),
            ]
        )

    left = end_evidence(support, pos, rgb[:, :, [1, 7]])
    right = end_evidence(support[:, ::-1], pos[:, ::-1], rgb[:, :, [1, 7]][:, ::-1])
    return np.column_stack(
        [
            np.percentile(inside, [20, 50, 80], axis=1).T,
            (inside > 3).mean(1),
            np.median(abs(pos[:, 3:-3]), 1),
            abs(np.median(pos[:, 3:9], 1) - np.median(pos[:, -9:-3], 1)),
            np.median(noise[:, 3:-3], 1),
            np.minimum(left, right),
            np.maximum(left, right),
        ]
    )


class Strip:
    def __init__(self, outline, g, views):
        self.ctx = previous.Evidence(outline, g, views)
        self.edges = [wings.image_edges(v, g) for v in views]
        raw = np.concatenate(self.edges)
        rim = previous.geometry(self.ctx.shape.simplify(0.14))[3]
        self.spans = np.concatenate([raw, wings.cross_spans(raw, rim)]) if len(raw) else wings.EMPTY

    def options(self, seed):
        seed = canonical(seed)
        axis = units(seed[1] - seed[0])
        normal = axis[::-1] * [-1, 1]
        length = np.linalg.norm(seed[1] - seed[0])
        if not 1.10 < length < 22:
            return None
        fits, x = optical.alternatives(seed, self.ctx.readers, self.ctx.shape)
        if not len(fits):
            return None
        # Keep the photographed extrema of the crease and the intersections of visible straight edges.
        ranks = agreement.optical_score(x)
        optical_best = fits[ranks.argmax()]
        candidates = [seed, optical_best, *fits[np.argsort(-ranks, kind="stable")[:25]]]
        nearby = ordered(self.spans, seed)
        reach = min(2.4, 0.36 * length + 0.45)
        if len(nearby):
            d = nearby - seed
            near = (
                (abs(units(nearby[:, 1] - nearby[:, 0]) @ axis) > 0.91)
                & (abs(d @ normal).max(1) < min(1.1, 0.30 * length))
                & (abs(d @ axis).max(1) < reach)
            )
            for p in nearby[near]:
                u = units(p[1] - p[0])
                t = (seed - p[:1]) @ u
                projected = p[:1] + t[:, None] * u
                candidates.extend([p, projected, [p[0], projected[1]], [projected[0], p[1]]])
        # Retain colour-axis orientation while considering a neighbouring tip from the other fit.
        q = np.asarray(candidates)
        for p in (seed, optical_best):
            u = units(p[1] - p[0])
            proj = p[0] + ((q - p[0]) @ u)[:, :, None] * u
            candidates.extend(proj)
        p = np.asarray(candidates)
        keep = wings.unique(p, 0.09)
        p = p[keep]
        near = np.linalg.norm(p - seed, axis=2).max(1) <= reach
        valid = (
            near
            & covers(self.ctx.shape.buffer(0.002), linestrings(p))
            & (np.linalg.norm(p[:, 1] - p[:, 0], axis=1) > 0.85)
        )
        p = p[valid]
        if not len(p):
            return None
        q, geom, _ = self.ctx.orient(p)
        feats = []
        for start in range(0, len(q), 64):
            a = q[start : start + 64]
            captures = np.asarray([section_signal(reader, a) for reader in self.ctx.readers])
            feats.append(np.column_stack([captures.mean(0), captures.min(0)]))
        photo = np.concatenate(feats)
        v = units(p[:, 1] - p[:, 0])
        offsets = p - seed
        # Optical and segment fit are independent ways to locate the same physical crease.
        opt_dist = np.linalg.norm(p - optical_best, axis=2)
        station = p[:, :1] + (p[:, 1:] - p[:, :1]) * np.linspace(0.08, 0.92, 9)[None, :, None]
        line_feats = []
        for edges in self.edges:
            if not len(edges):
                line_feats.append(np.zeros((len(q), 5)))
                continue
            eu = units(edges[:, 1] - edges[:, 0])
            size = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
            vectors = station[:, :, None] - edges[None, None, :, 0]
            along = (vectors * eu).sum(-1)
            perp = abs((vectors * (eu[:, ::-1] * [-1, 1])).sum(-1))
            out = np.maximum(-along, along - size).clip(0)
            agreement_ = abs(v @ eu.T)
            support = np.exp(
                -0.5 * (perp / 0.25) ** 2 - 0.5 * (out / 0.36) ** 2 - 18 * (1 - agreement_)[:, None]
            ).max(2)
            nearest = np.linalg.norm(p[:, :, None] - edges.reshape(-1, 2), axis=3).min(2)
            line_feats.append(
                np.column_stack(
                    [
                        support.mean(1),
                        np.percentile(support, 20, axis=1),
                        np.minimum(support[:, 0], support[:, -1]),
                        nearest.min(1),
                        nearest.max(1),
                    ]
                )
            )
        coords = np.column_stack(
            [
                geom,
                np.full(len(p), length),
                np.linalg.norm(offsets, axis=2).min(1),
                np.linalg.norm(offsets, axis=2).max(1),
                abs(v @ axis),
                opt_dist.min(1),
                opt_dist.max(1),
                np.full(len(p), len(self.edges)),
            ]
        )
        features = np.column_stack(
            [coords, photo, np.min(line_feats, axis=0), np.mean(line_feats, axis=0)]
        )
        return p, features.astype("f4")


def utility(pred):
    match, share, ends, bearing, supported, _ = pred.T
    return 0.27 * match + 0.18 * share + 0.23 * ends + 0.20 * bearing + 0.12 * supported


def paired_features(x):
    """Compare the same roof on its native intensity scale, including the two ends."""
    delta = x - x[0]
    span = np.maximum(np.ptp(x, axis=0), 0.15)
    return np.column_stack([x, delta, delta / span])


def branch_features(x):
    """One vote per physical branch, independent of how many alternative tips it generated."""
    return np.r_[
        x[0], np.median(x, axis=0), np.percentile(x, 85, axis=0) - np.percentile(x, 15, axis=0)
    ]


def two_stop_scores(paths, x, pack):
    relative = estimates(paired_features(x), pack["fit"])
    # The ranker learns relative gains on the same physical branch. A visible crop cannot
    # change the score merely by having darker paint than the other training roofs.
    relative -= relative[0]
    rank = utility(relative)
    present = float(estimates(branch_features(x)[None], pack["branch"])[0, 0])
    return paths, rank, present


def refine(current, earlier, outline, g, views):
    """Only reconsider an explicitly withdrawn branch or a corroborated automatic crease."""
    if current.get("valleyColourSpans") or not views:
        return current
    existing = previous.branches(current)
    prior = previous.branches(earlier)
    withdrawn = [
        c["line"]
        for c in current.get("colourEdgeJunctions", {}).get("changes", [])
        if c["action"] == "withdraw" and c["line"] in prior and c["line"] not in existing
    ]
    free = [
        c["line"]
        for c in earlier.get("confirmedWingCreases", {}).get("changes", [])
        if c["line"] in existing
    ]
    if not (withdrawn or free):
        return current
    strip = Strip(outline, g, views)
    card, forest = registered()
    policy, photo_head = photo_model()
    result = current
    log = []
    for recovering, ids in ((False, free), (True, withdrawn)):
        for ident in dict.fromkeys(ids):
            line = (prior if recovering else existing)[ident]
            if wings.protected(line):
                continue
            seed = canonical(np.asarray(line["points"]) * g)
            obs = compact_options(strip, seed, forest)
            if obs is None:
                continue
            observed = agreement_policy()
            paths, features, valid, confidence = obs
            eligible = []
            key = "recover" if recovering else "rotate"
            gate = observed[key]
            extension = None
            if recovering:
                shared = shared_policy()
                if shared_section(paths, features, valid, shared["policy"]):
                    eligible.append((paths[8], "overlap in both photographs", None))
                extension = shared["fullExtension"]["confidence"]
            if witnessed(features, gate) and (
                not recovering
                or (
                    extension is not None
                    and confidence >= extension
                    and witnessed(features, observed["observed"])
                )
            ):
                index = observed[key + "Fit"]
                if valid[index]:
                    photo_path = (
                        bounded_stops(seed, paths[index], gate["maxMoveM"])
                        if recovering
                        else paths[index]
                    )
                    eligible.append((photo_path, "two photographs", None))
            if recovering:
                retention, section_head = retention_model()
                candidates, signals, valid = retention_options(strip, seed, obs)
                rank = retention_scores(candidates, signals, section_head)
                eligible.extend(
                    (candidates[j], "supported section", float(rank[j]))
                    for j in np.argsort(-rank, kind="stable")
                    if valid[j] and rank[j] >= retention["threshold"]
                )
            else:
                rank = choice_scores(features[:8], photo_head)
                eligible.extend(
                    (paths[j], "paired fit", float(rank[j]))
                    for j in np.argsort(-rank, kind="stable")
                    if valid[j] and j and rank[j] > policy["threshold"]
                )
            for selected, method, fit_score in eligible:
                if recovering:
                    offer = dict(
                        points=(selected / g).tolist(),
                        score=confidence,
                        pairScore=0.0,
                        mate=None,
                        junctionEvidence=True,
                    )
                    updated = wings.draw(
                        result, outline, g, [offer], {}, dict(add=0.0, pair=2.0, withdraw=0.0)
                    )
                    if updated is result:
                        updated = previous.open_internal(result, outline, g, offer)
                else:
                    updated = previous.refit_existing(result, outline, g, ident, selected)
                if updated is None or updated is result:
                    continue
                # Replacing a withdrawn eye-visible seam clears its superseded review overlay.
                if recovering and any(q["id"] == ident for q in updated.get("visibleSeams", [])):
                    seams = [q for q in updated["visibleSeams"] if q["id"] != ident]
                    count = len(updated["visibleSeams"]) - len(seams)
                    audit = updated.get("faceAudit", {})
                    updated = {
                        **updated,
                        "visibleSeams": seams,
                        "faceAudit": {
                            **audit,
                            "uncertainBoundaries": max(
                                0, audit.get("uncertainBoundaries", 0) - count
                            ),
                        },
                    }
                result = updated
                log.append(
                    dict(
                        action="recover" if recovering else "refit",
                        line=ident,
                        score=round(confidence, 4),
                        method=method,
                        fitScore=round(fit_score, 4) if fit_score is not None else None,
                        points=(selected / g).round(6).tolist(),
                    )
                )
                break
    if not log:
        return current
    return {
        **result,
        "valleyColourSpans": dict(
            weights=card["weights"], placement=policy["weights"], changes=log
        ),
    }


def compare(graph, roof, g, views):
    if not views or wings.active_outline(graph, roof, g) is None:
        return graph, graph
    inputs = wings.observe(graph, roof, g, views, wings.registered()[1], wings.field_models()[0])
    if inputs is None:
        return graph, graph
    earlier, legacy, candidates = previous.earlier(graph, inputs, g, views)
    outline = inputs[0]
    card, weights = previous.registered()
    setting = card["policy"]["single" if len(views) == 1 else "multiple"]
    prop = (
        dict(offers=[])
        if setting.get("preservePrevious")
        else previous.proposals(graph, earlier, legacy, candidates, outline, g, views, weights)
    )
    current = previous.finish(graph, earlier, legacy, outline, g, views, prop, card, weights)
    return current, refine(current, earlier, outline, g, views)


def revise(graph, roof, g, views):
    if graph.get("valleyColourSpans"):
        return graph
    return compare(graph, roof, g, views)[1]


def photographed_options(strip, seed, base):
    """Fit each capture independently and locate colour breaks at the two ends of one bearing."""
    seed = canonical(seed)

    def fit(readers):
        paths, x = optical.alternatives(seed, readers, strip.ctx.shape)
        if not len(paths):
            return seed
        return paths[int(np.argmax(agreement.optical_score(x)))]

    if not len(strip.ctx.readers):
        return None
    fits = np.asarray([fit([r]) for r in strip.ctx.readers])
    combined = fit(strip.ctx.readers) if len(fits) > 1 else fits[0]
    common = np.mean(fits, axis=0)
    u = units(common[1] - common[0])
    joint = units(combined[1] - combined[0])
    projected = common[0] + ((seed - common[0]) @ u)[:, None] * u
    original_stops = combined[0] + ((seed - combined[0]) @ joint)[:, None] * joint
    # The two photos can lose different tips under shadow or flashing. Their intersection on
    # the common axis is the part both photos observed, even when their extreme tips disagree.
    stations = (fits - common[0]) @ u
    start = stations.min(1).max()
    end = stations.max(1).min()
    shared = common[0] + np.array([start, max(start, end)])[:, None] * u
    direction = units(fits[:, 1] - fits[:, 0])
    gap = np.max(np.degrees(np.arccos(abs(direction @ u).clip(0, 1))))
    lateral = np.max(abs((fits - common) @ (u[::-1] * [-1, 1])))
    tips = np.max(np.linalg.norm(fits - common, axis=2))
    paths = np.array(
        [
            seed,
            combined,
            common,
            projected,
            original_stops,
            (common + combined) / 2,
            [common[0], projected[1]],
            [projected[0], common[1]],
            shared,
        ]
    )
    signals = np.stack([section_signal(r, paths) for r in strip.ctx.readers])
    # Frontage, flashings and roof steps can make strong colour edges. Compare both ends of
    # each image with the original call, then let the trained filter estimate the action gain.
    img = np.column_stack([signals.mean(0), signals.min(0)])
    delta = paths - seed
    axis = units(seed[1] - seed[0])
    x = np.column_stack(
        [
            img,
            img - img[0],
            strip.ctx.orient(paths)[1],
            np.tile([*base, gap, lateral, tips, len(fits)], (len(paths), 1)),
            abs(units(paths[:, 1] - paths[:, 0]) @ axis),
            np.sort(np.linalg.norm(delta, axis=2), axis=1),
            np.min(delta @ axis, axis=1),
            np.max(delta @ axis, axis=1),
        ]
    )
    valid = covers(strip.ctx.shape.buffer(0.002), linestrings(paths)) & (
        np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) > 0.8
    )
    return paths, x.astype("f4"), valid


@cache
def photo_model():
    card = json.loads(MODEL.with_name(MODEL.name + "-photo.json").read_bytes())
    path = MODEL.with_name(MODEL.name + "-photo.npz")
    if card["parent"] != hashlib.sha256(MODEL.with_suffix(".json").read_bytes()).hexdigest():
        raise ValueError("The parent valley checkpoint has changed")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Unexpected photographed-junction model")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def compact_options(strip, seed, forest):
    obs = strip.options(seed)
    if obs is None or not np.allclose(obs[0][0], seed):
        return None
    _, rank, prob = two_stop_scores(*obs, forest)
    physical = photographed_options(strip, seed, [prob, rank.max()])
    if physical is None:
        return None
    paths, x, valid = physical
    return paths, x, valid, prob


def choice_scores(x, head):
    gains = estimates(x, head)
    # The measured losses are on a common seed and the same two physical junctions.
    d = gains - gains[0]
    return 0.19 * d[:, 0] + 0.23 * d[:, 1] + 0.20 * d[:, 2] + 0.27 * d[:, 3] + 0.11 * d[:, 4]


def retention_options(strip, seed, compact):
    """Shorten a branch to the supported part when one end has no photographed junction."""
    p, x, valid, _ = compact
    p, valid = p[:8], valid[:8]
    axes = p[[0, 1, 2, 3, 4]]
    t = np.array([[0.0, 0.86], [0.14, 1.0], [0.10, 0.90]])
    trimmed = (
        axes[:, :1, None] + (axes[:, 1:, None] - axes[:, :1, None]) * t[None, :, :, None]
    ).reshape(-1, 2, 2)
    candidates = np.concatenate([p, trimmed])
    extra = []
    for candidate in candidates:
        length = np.linalg.norm(candidate[1] - candidate[0])
        u = units(candidate[1] - candidate[0])
        n = u[::-1] * [-1, 1]
        group = []
        for edges in strip.edges:
            if not len(edges):
                group.append(np.zeros(6))
                continue
            v = units(edges[:, 1] - edges[:, 0])
            along = (edges - candidate[0]) @ u
            across = (edges - candidate[0]) @ n
            overlap = (np.minimum(length, along.max(1)) - np.maximum(0, along.min(1))).clip(0)
            same = abs(v @ u)
            aligned = (
                (same**48)
                * np.exp(-0.5 * (abs(across).mean(1) / 0.30) ** 2)
                * np.minimum(1, overlap / max(length, 0.1))
            )
            junction = []
            for tip in candidate:
                vec = tip - edges[:, 0]
                s = (vec * v).sum(1)
                normal = abs((vec * (v[:, ::-1] * [-1, 1])).sum(1))
                gap = np.maximum(-s, s - np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)).clip(0)
                junction.append(
                    np.max(
                        (1 - same**4) * np.exp(-0.5 * (normal / 0.3) ** 2 - 0.5 * (gap / 0.32) ** 2)
                    )
                )
            group.append(
                [
                    aligned.max(),
                    *sorted(junction),
                    np.median(same),
                    np.max(overlap[same > 0.93], initial=0) / (length + 0.01),
                    len(edges),
                ]
            )
        extra.append([*np.min(group, 0), *np.mean(group, 0)])
    q, geo, _ = strip.ctx.orient(candidates)
    sig = np.asarray([section_signal(r, q) for r in strip.ctx.readers])
    cand = np.column_stack(
        [
            geo,
            sig.min(0),
            sig.mean(0),
            extra,
            np.tile(x[0, -11:-5], (len(q), 1)),
            np.sort(np.linalg.norm(candidates - seed, axis=2), axis=1),
        ]
    )
    valid = np.r_[valid, covers(strip.ctx.shape.buffer(0.002), linestrings(trimmed))]
    return candidates, cand.astype("f4"), valid


@cache
def retention_model():
    card = json.loads(MODEL.with_name(MODEL.name + "-retention.json").read_bytes())
    path = MODEL.with_name(MODEL.name + "-retention.npz")
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]
        or card["placement"] != photo_model()[0]["weights"]
    ):
        raise ValueError("Unexpected valley retention calibration")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def retention_scores(paths, x, head):
    hit, covered, unsupported = estimates(x, head).T
    size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    return 1.8 * hit + covered * size - 0.65 * unsupported * size


def bounded_stops(before, photo, cap):
    delta = photo - before
    lengths = np.linalg.norm(delta, axis=1)
    return before + delta * np.minimum(1.0, cap / np.maximum(lengths, 1e-9))[:, None]


@cache
def agreement_policy():
    card = json.loads(MODEL.with_name(MODEL.name + "-agreement.json").read_bytes())
    if card["weights"] != photo_model()[0]["weights"]:
        raise ValueError("Photo agreement belongs to a different model")
    return card


def witnessed(features, gate):
    if not gate or features[0, -6] < 2:
        return False
    gap, offset, tips = features[0, -9:-6]
    return gap <= gate["degrees"] and offset <= gate["normalM"] and tips <= gate["tipM"]


@cache
def shared_policy():
    card = json.loads(MODEL.with_name(MODEL.name + "-shared.json").read_bytes())
    if card["weights"] != photo_model()[0]["weights"]:
        raise ValueError("Shared-section calibration belongs to a different model")
    return card


def shared_section(paths, features, valid, gate):
    if not gate or not valid[8] or features[0, -6] < 2:
        return False
    angle, offset = features[0, -9:-7]
    lengths = np.linalg.norm(paths[[0, 8], 1] - paths[[0, 8], 0], axis=1)
    return (
        angle <= 5
        and offset <= 0.25
        and lengths[1] >= gate["overlap"] * lengths[0]
        and features[8, 3] >= gate["visible"]
        and features[0, -11] >= gate["confidence"]
    )

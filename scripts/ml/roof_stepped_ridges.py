"""Draw successive pitched roof wings from paired eave steps and the original aerial."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from . import roof_axis_selection as parent
from . import roof_ridge_spans as wings

model = parent.model
VERSION = "stepped-wing-ridges-v19"
REGISTRATION = model.REGISTRATION.with_name("stepped-wing-ridges-v19.json")
FEATURES = (
    "bridge",
    "wing_count",
    "width_m",
    "shortest_m",
    "step_share",
    "min_seam_span",
    "min_seam_contrast",
    "min_polarity",
    "offset_scatter_m",
    "max_drift_m",
    "old_wing_support",
    "min_seam_agreement",
    "mean_registration_m",
    "old_anchor_share",
    "min_shape_seam_gap_m",
    "optical",
    "candidate_support",
    "worst_existing_offset_m",
    "bridge_gable_end_error_m",
    "complete_native_anchor",
)


@dataclass
class Wing:
    edges: tuple
    u: np.ndarray
    width: float
    axis: np.ndarray


@dataclass
class Observation:
    axis: np.ndarray
    seam: np.ndarray
    width: float
    span: float
    contrast: float
    polarity: float
    offset: float
    drift: float


@dataclass
class Proposal:
    ids: tuple
    lines: list
    method: str
    features: np.ndarray


def unit(p):
    return model.continuity.unit(p)


def transverse(u):
    return model.continuity.perpendicular(u)


def span_in(p, reference):
    u, length = unit(reference)
    t = np.sort((p - reference[0]) @ u)
    return max(0.0, min(length, t[1]) - max(0.0, t[0]))


def offsets(p, ref, g):
    return (p - ref[0]) @ transverse(unit(ref)[0]) * g


def extent_on_roof(roof, centre, u, ends, g):
    # Give an internal step half a source pixel of endpoint uncertainty. At an outer
    # gable the polygon clips it exactly. A ridge may never jump a hole or courtyard.
    probe = LineString(centre + (ends + np.array([-0.50, 0.50]))[:, None] * u)
    cut = roof.intersection(probe)
    if cut.geom_type != "LineString" or cut.is_empty or cut.distance(Point(centre)) * g > 0.02:
        return None
    return model.oriented(np.asarray(cut.coords)[[0, -1]], u)


def eave_groups(roof, g):
    if roof.geom_type != "Polygon" or roof.is_empty or not roof.is_valid or len(roof.interiors):
        return []
    outline = orient(roof.simplify(0.28 / g, preserve_topology=True), sign=1)
    ring = np.asarray(outline.exterior.coords)
    edges = np.stack((ring[:-1], ring[1:]), axis=1)
    if not 8 <= len(edges) <= 56:
        return []
    sizes, directions, normals = wings.directions(edges)
    bank = []
    for i, j in combinations(np.flatnonzero(sizes * g >= 3.8), 2):
        if directions[i] @ directions[j] > -0.985:
            continue
        u = directions[i] - directions[j]
        u = u / np.linalg.norm(u)
        n = transverse(u)
        if (edges[j].mean(0) - edges[i].mean(0)) @ normals[i] <= 0:
            continue
        origin = (edges[i].mean(0) + edges[j].mean(0)) / 2
        along = np.sort((edges[[i, j]] - origin) @ u, axis=1)
        lo, hi = along[:, 0].max(), along[:, 1].min()
        if (hi - lo) * g < 3.7 or (hi - lo) < 0.68 * np.max(np.diff(along, axis=1)):
            continue
        if np.max(np.ptp(along, axis=0)) * g > min(2.8, (hi - lo) * g * 0.32):
            continue
        width = (edges[j].mean(0) - edges[i].mean(0)) @ n
        if not 3.3 <= width * g <= 21:
            continue
        # Interpolate the eave midpoints at one common station, including skewed gables.
        lateral = []
        for k in (i, j):
            mid = edges[k].mean(0) - origin
            lateral.append(float(mid @ n - (mid @ u) * (directions[k] @ n) / (directions[k] @ u)))
        centre = origin + np.mean(lateral) * n
        ends = np.array([along.min(), along.max()])
        p = extent_on_roof(roof, centre, u, ends, g)
        if p is not None and np.linalg.norm(p[1] - p[0]) >= 0.92 * (hi - lo):
            bank.append(Wing((int(i), int(j)), u, width * g, p))
    linked = {i: set() for i in range(len(bank))}
    for i, j in combinations(range(len(bank)), 2):
        a, b = bank[i], bank[j]
        if abs(a.u @ b.u) < 0.986 or min(a.width, b.width) < 0.71 * max(a.width, b.width):
            continue
        # Both eaves must step in the same direction. Each pair is connected by an
        # actual short transverse edge on each side of the ordered exterior ring.
        matches = []
        for e in a.edges:
            for f in b.edges:
                diff = (f - e) % len(edges)
                if diff not in (2, len(edges) - 2):
                    continue
                connector = (e + 1) % len(edges) if diff == 2 else (f + 1) % len(edges)
                if (
                    abs(directions[e] @ directions[f]) >= 0.982
                    and abs(directions[connector] @ a.u) < 0.45
                ):
                    matches.append((e, f))
        if len(matches) != 2 or min(len({pair[k] for pair in matches}) for k in (0, 1)) != 2:
            continue
        displacement = np.array(
            [(edges[f].mean(0) - edges[e].mean(0)) @ transverse(a.u) * g for e, f in matches]
        )
        if displacement.prod() <= 0 or min(abs(displacement)) < 0.43:
            continue
        shift = abs((b.axis.mean(0) - a.axis.mean(0)) @ transverse(a.u)) * g
        if not 0.5 <= shift <= min(4.5, 0.38 * max(a.width, b.width)):
            continue
        linked[i].add(j)
        linked[j].add(i)
    seen, groups = set(), []
    for i, neighbours in linked.items():
        if i in seen or not neighbours:
            continue
        pending = [i]
        cluster = set()
        while pending:
            ix = pending.pop()
            if ix not in cluster:
                cluster.add(ix)
                pending.extend(linked[ix] - cluster)
        seen.update(cluster)
        if (
            not 2 <= len(cluster) <= 8
            or sum(len(linked[k]) for k in cluster) != 2 * (len(cluster) - 1)
            or any(len(linked[k]) > 2 for k in cluster)
        ):
            continue
        group = sorted((bank[k] for k in cluster), key=lambda a: float(a.axis.mean(0) @ bank[i].u))
        groups.append(group)
    return groups


def observe(frame, group):
    common = group[0].u
    observations = []
    for wing in group:
        axis = model.oriented(wing.axis, common)
        u, length = unit(axis)
        segs, directions, sizes = frame.transverse
        indices = np.flatnonzero(
            (abs(directions @ u) >= 0.991) & (sizes >= 0.57 * length) & (sizes <= 1.16 * length)
        )
        choices = []
        for k in indices:
            p = model.oriented(segs[k], u)
            off = offsets(p, axis, frame.g)
            if (
                abs(off).max() > min(1.75, wing.width * 0.17)
                or span_in(p, axis) < 0.91 * sizes[k]
                or span_in(p, axis) < 0.55 * length
                or not frame.safe.covers(LineString(p))
            ):
                continue
            profile = model.optical.profile(frame, p)
            span = span_in(p, axis) / length
            q = (
                span
                * (0.16 + max(profile[0], 0.15))
                * (0.12 + profile[1])
                / (1 + abs(off.mean()) * 0.20)
            )
            obs = Observation(
                axis,
                p,
                wing.width,
                span,
                profile[1],
                profile[3],
                float(off.mean()),
                float(np.ptp(off)),
            )
            choices.append((q, obs))
        if not choices:
            return []
        observations.append(max(choices, key=lambda item: item[0])[1])
    return observations


def member(p, wing, g):
    u, length = unit(p)
    w, span = unit(wing.axis)
    if abs(u @ w) < 0.966:
        return False
    t = np.sort((p - wing.axis[0]) @ w)
    lo, hi = max(0, t[0]), min(span, t[1])
    if hi - lo < min(length, span) * 0.35 or (hi - lo) * g < 1.4:
        return False
    # Evaluate lateral position only within this wing's own eave interval.
    probes = wing.axis[0] + np.array([lo, hi])[:, None] * w
    d = np.abs(offsets(probes, p, g))
    return d.mean() <= min(1.9, wing.width * 0.19) and d.max() <= 2.3


def candidates(wings_seen, graph, g):
    if not wings_seen:
        return []
    rows = [r for r in graph["lines"] if r["kind"] == "ridge"]
    covers = {}
    by = {r["id"]: np.asarray(r["points"], float) for r in rows}
    for r in rows:
        hit = [j for j, w in enumerate(wings_seen) if member(by[r["id"]], w, g)]
        if hit and r.get("source") not in model.pair_model.SOURCES:
            return []
        if hit:
            covers[r["id"]] = hit
    ids = tuple(sorted(covers))
    if not ids:
        return []
    group = wings_seen
    assigned = [[] for _ in group]
    spans = [unit(w.axis)[1] for w in group]
    bridge = False
    for key, js in covers.items():
        p = by[key]
        length = unit(p)[1]
        if (
            len(js) > 1
            and sum(span_in(p, group[j].axis) for j in js) >= 0.76 * length
            and all(span_in(p, group[j].axis) >= 0.48 * spans[j] for j in js)
        ):
            bridge = True
            continue
        if len(js) == 1 and span_in(p, group[js[0]].axis) >= 0.76 * length:
            assigned[js[0]].append(key)
    if not bridge and any(not local for local in assigned):
        return []
    # Do not sweep up spurious diagonals crossing a ridge junction between wings.
    used = {
        i
        for i in ids
        if len(covers[i]) > 1
        and sum(span_in(by[i], group[j].axis) for j in covers[i]) >= 0.76 * unit(by[i])[1]
        and all(span_in(by[i], group[j].axis) >= 0.48 * spans[j] for j in covers[i])
    }
    used.update(i for local in assigned for i in local)
    if not bridge and (len(used) <= len(group) or not any(len(local) >= 2 for local in assigned)):
        return []
    # A coherent normal displacement across adjacent wings separates the ridge crest
    # from skylight or tile edges, which generally occur on only one section.
    width = np.array([w.width for w in group])
    signed = np.array([w.offset for w in group])
    step = [
        abs((b.axis.mean(0) - a.axis.mean(0)) @ transverse(unit(a.axis)[0])) * g
        for a, b in zip(group, group[1:], strict=False)
    ]
    agreement = [
        max((np.exp(-abs(offsets(by[i], w.seam, g)).mean() / 0.60) for i in local), default=0)
        for local, w in zip(assigned, group, strict=True)
    ]
    anchors = [
        max((min(1, span_in(by[i], w.seam) / unit(w.seam)[1]) for i in local), default=0)
        for local, w in zip(assigned, group, strict=True)
    ]
    common = unit(group[0].axis)[0]
    ordered = sorted(group, key=lambda w: float(w.axis.mean(0) @ common))
    caps = np.asarray(
        [model.oriented(ordered[0].axis, common)[0], model.oriented(ordered[-1].axis, common)[1]]
    )
    end_error = min(
        (
            np.linalg.norm(model.oriented(by[i], common) - caps, axis=1).max() * g
            for i in used
            if len(covers[i]) == len(group)
        ),
        default=5.0,
    )
    native_anchor = max(
        (
            span_in(by[i], w.seam)
            / max(unit(w.seam)[1], unit(by[i])[1])
            * np.exp(-abs(offsets(by[i], w.seam, g)).max() / 0.45)
            for local, w in zip(assigned, group, strict=True)
            for i in local
        ),
        default=0.0,
    )
    facts = [
        bridge,
        len(group),
        width.mean(),
        min(spans) * g,
        min(step) / width.mean(),
        min(w.span for w in group),
        min(w.contrast for w in group),
        min(w.polarity for w in group),
        np.ptp(signed),
        max(w.drift for w in group),
        np.mean([bool(z) for z in assigned]),
        min(agreement),
        np.mean(abs(signed)),
        min(anchors),
        min(abs(signed)),
    ]
    out = []
    for method in ("gable", "seam"):
        lines = [w.axis if method == "gable" else w.seam for w in group]
        # Independent wings can overlap at their stepped ends. Never emit a coextensive
        # second ridge on the same face, including one retained outside this proposal.
        retained = [by[i] for i in by if i not in used]
        if any(duplicate(a, b, g) for a in lines for b in retained) or any(
            duplicate(a, b, g) for a, b in combinations(lines, 2)
        ):
            continue
        support = [
            max((np.exp(-abs(offsets(by[i], p, g)).mean() / 0.6) for i in local), default=0)
            for p, local in zip(lines, assigned, strict=True)
        ]
        fx = [
            *facts,
            method == "seam",
            np.mean(support),
            max(abs(offsets(w.seam, p, g)).mean() for w, p in zip(group, lines, strict=True)),
        ]
        fx.extend((min(5.0, end_error), native_anchor))
        out.append(Proposal(tuple(sorted(used)), lines, method, np.asarray(fx, float)))
    return out


def duplicate(a, b, g):
    u, la = unit(a)
    v, lb = unit(b)
    if (
        abs(u @ v) < 0.98
        or span_in(a, b) < 0.50 * min(la, lb)
        or span_in(b, a) < 0.50 * min(la, lb)
    ):
        return False
    return min(abs(offsets(a, b, g)).mean(), abs(offsets(b, a, g)).mean()) <= 1.02


def supported_side_branch(frame, group, rows):
    # A short oblique ridge with two photographed endpoints can be a roof return.
    # Replacing the whole group would swallow its junction. Keep this drawing for review.
    native, directions, lengths = frame.transverse
    for row in rows:
        p = np.asarray(row["points"], float)
        u, length = unit(p)
        for w in group:
            v, full = unit(w.seam)
            if not 0.92 <= abs(u @ v) <= 0.992 or length > 0.55 * full or not member(p, w, frame.g):
                continue
            parallel = (abs(directions @ u) >= 0.985) & (abs(lengths - length) * frame.g <= 0.60)
            for observed in native[parallel]:
                ends = model.oriented(observed, u)
                if np.linalg.norm(ends - p, axis=1).max() * frame.g <= min(0.30, 1.4 * frame.g):
                    return True
    return False


def proposals(frame, graph, groups, evidence=None):
    groups_out = []
    for group in groups:
        options = candidates(group, graph, frame.g)
        if not options:
            continue
        # Inspect every visible ridge hypothesis, even when drawing only high-confidence lines.
        # A lower-confidence return can veto deletion without being added to the automatic tier.
        ridges = [
            r
            for r in (evidence if evidence is not None else graph)["lines"]
            if r["kind"] == "ridge"
        ]
        if any(
            r.get("source") not in model.pair_model.SOURCES
            and any(member(np.asarray(r["points"]), w, frame.g) for w in group)
            for r in ridges
        ):
            continue
        if not supported_side_branch(frame, group, ridges):
            groups_out.append(options)
    return groups_out


def line_assignments(option, rows, g):
    # Retain exact or best-covered IDs first. A formerly spanning line can belong to
    # only one new wing; additional wings get fresh IDs independent of iteration order.
    offered = []
    for j, axis in enumerate(option.lines):
        for ident in option.ids:
            old = np.asarray(rows[ident]["points"], float)
            common = span_in(old, axis) * g
            if common < 1.35:
                continue
            length = unit(axis)[1] * g
            old_length = unit(old)[1] * g
            old = model.oriented(old, unit(axis)[0])
            exact = np.allclose(old, axis, rtol=0, atol=0.00012)
            agreement = common / max(length, old_length) / (1 + abs(offsets(axis, old, g)).mean())
            offered.append((not exact, -agreement, ident, j))
    assigned = {}
    used = set()
    for _, _, ident, j in sorted(offered):
        if ident not in used and j not in assigned:
            assigned[j] = ident
            used.add(ident)
    return assigned


def redraw(layer, option, g, score):
    original = {r["id"]: r for r in layer["lines"]}
    assignment = line_assignments(option, original, g)
    consumed = set(option.ids)
    updated = {}
    for j, line in enumerate(option.lines):
        rounded = np.round(line, 4)
        ident = assignment.get(j)
        if ident:
            prior = original[ident]
            oriented = model.oriented(rounded, unit(np.asarray(prior["points"], float))[0])
            if np.allclose(oriented, prior["points"], rtol=0, atol=0.00011):
                updated[ident] = prior
                continue
            points = oriented.tolist()
        else:
            canonical = min(tuple(rounded.flat), tuple(rounded[::-1].flat))
            ident = (
                "step-ridge-"
                + hashlib.sha256(np.asarray(canonical, dtype="<f8").tobytes()).hexdigest()[:12]
            )
            if ident in original or ident in updated:
                raise ValueError("Generated wing ID collides with existing line")
            points = rounded.tolist()
        updated[ident] = dict(
            id=ident, kind="ridge", points=points, source="steppedWingRidge", score=round(score, 6)
        )
    new = [
        updated.get(r["id"], r)
        for r in layer["lines"]
        if r["id"] not in consumed or r["id"] in updated
    ]
    new.extend(line for ident, line in updated.items() if ident not in original)
    receipt = dict(
        method=option.method,
        inputs=[original[i] for i in option.ids],
        outputs=list(updated.values()),
    )
    return new, receipt


def physically_supported(x, method):
    d = dict(zip(FEATURES, x, strict=True))
    # A through-going old line registers the gable model to the outline. Where each
    # wing already has ridge fragments, use a full optical seam corroborated by them.
    if bool(d["bridge"]) != (method == "gable"):
        return False
    if (
        d["min_seam_span"] < 0.64
        or d["min_seam_contrast"] < 0.055
        or d["min_polarity"] < 0.48
        or d["max_drift_m"] > 0.85
    ):
        return False
    if method == "gable":
        return d["offset_scatter_m"] <= 0.50 and d["mean_registration_m"] <= 1.0
    return (
        d["min_seam_agreement"] >= 0.38
        and d["old_anchor_share"] >= 0.26
        and d["offset_scatter_m"] <= 0.78
    )


def corroborated(x, method):
    d = dict(zip(FEATURES, x, strict=True))
    if (
        d["min_seam_span"] < 0.74
        or d["min_seam_contrast"] < 0.14
        or d["min_polarity"] < 0.79
        or d["max_drift_m"] > 0.55
    ):
        return False
    if method == "gable":
        return d["bridge_gable_end_error_m"] < 0.60 and d["offset_scatter_m"] < 0.30
    return d["complete_native_anchor"] >= 0.86 and d["min_seam_agreement"] >= 0.50


def cutoff(x, method, threshold):
    return threshold["corroborated"] if corroborated(x, method) else threshold[method]


def probability(x, policy):
    policy = policy["heads"]["seam" if x[FEATURES.index("optical")] else "gable"]
    learned = x[: FEATURES.index("bridge_gable_end_error_m")]
    z = (learned - np.asarray(policy["mean"])) / np.asarray(policy["scale"])
    value = policy["bias"] + np.asarray(policy["weights"]) @ z
    return float(1 / (1 + np.exp(-np.clip(value, -35, 35))))


def apply(layer, groups, g, policy):
    ranked = []
    for group in groups:
        for option in group:
            if physically_supported(option.features, option.method):
                score = probability(option.features, policy)
                if score >= cutoff(option.features, option.method, policy["minimum"]):
                    ranked.append((-score, option.ids, option))
    current = layer
    receipts = []
    used = set()
    added = []
    for neg, ids, option in sorted(ranked, key=lambda v: v[:2]):
        if used.intersection(ids) or any(duplicate(a, b, g) for a in added for b in option.lines):
            continue
        lines, receipt = redraw(current, option, g, -neg)
        if lines == current["lines"]:
            continue
        current = {**current, "lines": lines}
        used.update(ids)
        added.extend(option.lines)
        receipts.append(receipt)
    changed = {
        r["id"] for d in receipts for r in d["inputs"] if not any(r == new for new in d["outputs"])
    }
    live = {r["id"] for r in current["lines"]}

    def pending(key):
        return [
            a
            for a in layer.get(key, [])
            if set(a["lines"]) <= live and not changed.intersection(a["lines"])
        ]

    return {
        **current,
        "wingRidgeEdits": receipts,
        "parallelChecks": pending("parallelChecks"),
        "disputedPairs": pending("disputedPairs"),
        "parallelResolutions": [
            d
            for d in layer.get("parallelResolutions", [])
            if d["kept"] in live and d["withdrawn"] not in live
        ],
    }


@lru_cache(maxsize=2)
def release(raw, prior_raw):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["parent"] != model.pair_model.sha(prior_raw)
        or card["model"] != model.pair_model.sha(Path(__file__).read_bytes())
        or card["features"] != list(FEATURES)
    ):
        raise ValueError("Stepped roof model differs from the frozen evaluation")
    parent.release(prior_raw, model.parent.REGISTRATION.read_bytes())
    return {**card, "checkpointSha256": model.pair_model.sha(raw)}


def refine(photo, roof, g, base, card, groups=None):
    if groups is None:
        groups = eave_groups(roof, g)
    frame = model.optical.Aerial(photo, roof, g) if groups else None
    found = [obs for group in groups if (obs := observe(frame, group))]
    new = []
    for tier in (base, base["reviewCrests"]):
        new.append(
            apply(tier, proposals(frame, tier, found, base["reviewCrests"]), g, card["policy"])
        )
    return {
        **new[0],
        "reviewCrests": new[1],
        "version": VERSION,
        "checkpointSha256": card["checkpointSha256"],
    }


def predict(photo, roof, g):
    card = release(REGISTRATION.read_bytes(), model.REGISTRATION.read_bytes())
    base = parent.predict(photo, roof, g)
    if base["checkpointSha256"] != card["parent"]:
        raise ValueError("The parent ridge model changed during prediction")
    return refine(photo, roof, g, base, card)

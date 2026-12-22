"""Place drainage lines on measured face intersections and land free ends on supported junctions."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_crest_sections as parent
from . import roof_surface_parallel_review as parallel
from . import roof_trough_evidence as evidence

VERSION = "valley-placement-v28"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
WEIGHTS = parent.REGISTRATION.with_name("valley-placement-weights-v28.json")
digest = parent.parent.base.parent.weighted.file_hash
unit = evidence.unit
normal = evidence.normal


@dataclass
class Candidate:
    p: np.ndarray
    score: float
    source: str
    support: int


def optical_span(f, p):
    u, length = unit(p)
    t = np.sort((f.photo_lines - p[0]) @ u, axis=1)
    centre = (f.photo_lines.mean(axis=1) - p.mean(0)) @ normal(u)
    ok = (abs(f.optical_axes @ u) > 0.980) & (abs(centre) < 0.4)
    bounds = sorted((max(0.0, a), min(length, b)) for a, b in t[ok] if b > 0 and a < length)
    end = 0.0
    covered = 0.0
    for a, b in bounds:
        covered += max(0.0, b - max(end, a))
        end = max(end, b)
    return covered / length


def place_axis(f, p):
    # Fit the line through independently measured trough centres at several
    # stations; one dark edge of a valley flashing can be offset from its drain.
    u, length = unit(p)
    n = normal(u)
    low, _, _, offset, _ = evidence.sections(f, p)
    if low.sum() < 4:
        return p
    ts = np.linspace(0.12, 0.88, 7)[low]
    if np.ptp(ts) < 0.42:
        return p
    fit = np.polyfit(ts - 0.5, offset[low], 1)
    shifts = np.polyval(fit, [-0.5, 0.5])
    if max(abs(shifts)) > 0.55 or abs(shifts[1] - shifts[0]) > length * 0.13:
        return p
    q = p + shifts[:, None] * n
    return q if f.within(q) else p


def stations(f, positions, u):
    n = normal(u)
    width = 0.70
    ga, za, va = f.planes.sample(positions - width * n)
    gb, zb, vb = f.planes.sample(positions + width * n)
    _, zc, vc = f.planes.sample(positions)
    a, b = ga @ n, gb @ n
    shift = (za + width * a - zb + width * b) / np.maximum(b - a, 1e-6)
    return (
        va
        & vb
        & vc
        & (a < -0.09)
        & (b > 0.09)
        & (abs(shift) < 0.38)
        & (abs(za + width * a + shift * a - zc) < 0.23)
    )


def track_ends(f, p):
    q = p.copy()
    for i in (0, 1):
        u, length = unit(p[[1 - i, i]])
        dist = np.arange(-0.50, 2.41, 0.18)
        xy = p[i] + dist[:, None] * u
        good = stations(f, xy, u)
        if np.count_nonzero(good[dist <= 0]) < 2:
            continue
        # Cross one missing sample only when there is positive evidence at its far side.
        end = 0.0
        holes = 0
        for j in np.flatnonzero(dist > 0):
            if good[j]:
                holes = 0
                end = dist[j]
            else:
                holes += 1
                if holes == 2:
                    break
        if end > 0.2 and f.within(np.array([q[1 - i], p[i] + end * u])):
            q[i] = p[i] + end * u
    return q


def candidates(f, w):
    if f.planes is None:
        return []
    result = []
    seeds = [("survey", p) for p in evidence.tracks(f)]
    # Photographed creases provide a second bearing for small or weak returns.
    seeds.extend(("aerial_and_survey", p) for p in evidence.photo_candidates(f))
    for source, p in seeds:
        if not f.within(p):
            continue
        q = place_axis(f, p)
        active, _, _, _, _ = evidence.sections(f, q)
        if active.sum() < 4:
            continue
        q = track_ends(f, q)
        if not f.within(q):
            continue
        x = evidence.physical_features(f, q)
        score = evidence.surfaces.base.probability(x, w["physical"])
        count = int(evidence.sections(f, q)[0].sum())
        if score < w["physical"]["threshold"] or count < 5:
            continue
        if max(optical_span(f, q), evidence.surfaces.light(f.image, q)[2]) < 0.33:
            continue
        result.append(Candidate(q, score, source, count))
    result.sort(key=lambda c: -(min(unit(c.p)[1], 16) * (0.70 + 0.30 * c.score) + 0.15 * c.support))
    return result


def pinned(layer, row, g):
    p = np.asarray(row["points"]) * g
    other = [
        np.asarray(q) * g
        for line in layer["lines"]
        if line["id"] != row["id"]
        for q in line["points"]
    ]
    other.extend(np.asarray(a["point"]) * g for a in layer.get("apexes", []))
    return [bool(other and np.min(np.linalg.norm(np.asarray(other) - a, axis=1)) < 0.23) for a in p]


def protection(layer):
    keep = parent.parent.base.parent.weighted.pending(layer)
    keep.update(k for j in layer.get("gableAbutments", []) for k in j["ridges"])
    keep.update(
        q["after"]["id"] for edit in layer.get("endpointCompletionEdits", []) for q in edit["lines"]
    )
    return keep


def editable(line, protected):
    return (
        line["kind"] == "valley"
        and line["id"] not in protected
        and line.get("source") in evidence.surfaces.base.MACHINE
        and not line.get("checked")
        and not line.get("humanEdited")
    )


def conflicts(p, lines, g):
    geom = LineString(p)
    for r in lines:
        q = np.asarray(r["points"]) * g
        if evidence.near(p, q, 0.75, 0.23):
            return True
        crossing = geom.intersection(LineString(q))
        if crossing.is_empty:
            continue
        if all(crossing.distance(Point(tip)) > 0.17 for tip in p):
            return True
    return False


def finish(f, p, lines):
    q = evidence.extend_to_return(f, p)
    marks = ["measured", "measured"]
    if not np.array_equal(q, p):
        for i in (0, 1):
            if not np.array_equal(q[i], p[i]):
                u, _ = unit(q[[1 - i, i]])
                positions = np.array([p[1 - i] * 0.74 + p[i] * 0.26, p[1 - i] * 0.26 + p[i] * 0.74])
                _, heights, valid = f.planes.sample(positions)
                end_band = np.array([q[i] - 0.65 * u, q[i] - 0.37 * u])
                visible = optical_span(f, np.array([q[i] - 0.92 * u, q[i]])) >= 0.62
                if (
                    valid.all()
                    and heights[1] <= heights[0] + 0.18
                    and (visible or stations(f, end_band, u).all())
                ):
                    marks[i] = "concave_eave"
                else:
                    q[i] = p[i]
    anchors = [np.asarray(x) * f.g for r in lines for x in r["points"]]
    for i in (0, 1):
        if marks[i] == "concave_eave":
            continue
        u, _ = unit(q[[1 - i, i]])
        choices = []
        for point in anchors:
            d = point - q[i]
            side = abs(d @ normal(u))
            along = d @ u
            if not (-0.33 < along < 1.12 and side < 0.29 and np.linalg.norm(d) < 1.16):
                continue
            trial = q.copy()
            trial[i] = point
            if f.within(trial) and abs(unit(trial)[0] @ unit(q)[0]) > 0.987:
                choices.append((2.5 * side + abs(along), point))
        if choices:
            q[i] = min(choices, key=lambda it: it[0])[1]
            marks[i] = "joined"
    return q, marks


def contrary(f, p):
    # A displaced valley is repaired first. Only withdraw a line whose
    # position and both flanking alternatives consistently sit on a face or crest.
    u, _ = unit(p)
    counts = []
    for off in (-0.32, 0.0, 0.32):
        trough, crest, plane, _, valid = evidence.sections(f, p + off * normal(u))
        opposed = crest | plane
        if (
            valid.sum() < 6
            or trough.any()
            or opposed.sum() < 5
            or not (opposed[:2].any() and opposed[-2:].any())
        ):
            return None
        counts.append(int(opposed.sum()))
    return counts


def choose_replacement(f, row, p, anchors):
    base = np.asarray(row["points"]) * f.g
    if unit(p)[0] @ unit(base)[0] < 0:
        p = p[::-1].copy()
    u, size = unit(base)
    lo, hi = (p - base[0]) @ u
    if lo > 0.75 or hi < size - 0.75:
        return None
    p = p.copy()
    for i, locked in enumerate(anchors):
        if locked:
            if (
                np.linalg.norm(p[i] - base[i]) > 0.80
                or abs((base[i] - p[i]) @ normal(unit(p)[0])) > 0.38
            ):
                return None
            p[i] = base[i]
    if not f.within(p):
        return None
    old_ok, _, _, old_dist, _ = evidence.sections(f, base)
    ok, _, _, dist, _ = evidence.sections(f, p)
    if ok.sum() < 5 or ok.sum() + 1 < old_ok.sum():
        return None
    shift = abs((base.mean(0) - p.mean(0)) @ normal(unit(p)[0]))
    gain = unit(p)[1] - size
    old_error = np.median(abs(old_dist[old_ok])) if old_ok.any() else 0.6
    if (gain >= 0.48 and shift < 0.48) or (
        shift > 0.17
        and (ok.sum() > old_ok.sum() + 1 or np.median(abs(dist[ok])) + 0.09 < old_error)
    ):
        return p
    return None


def image_ends(f, row, lines, anchors):
    p = np.asarray(row["points"]) * f.g
    best = p.copy()
    changes = []
    if all(anchors):
        return None
    for i in (0, 1):
        if anchors[i]:
            continue
        u, length = unit(p[[1 - i, i]])
        if not len(f.reflex):
            continue
        choices = []
        for corner in f.reflex:
            d = corner - p[i]
            reach = d @ u
            if not 0.24 < reach < 2.05 or abs(d @ normal(u)) > 0.36:
                continue
            q = best.copy()
            q[i] = corner
            if not f.within(q) or abs(unit(q)[0] @ u) < 0.985:
                continue
            # The last observed piece and most of the extension must both
            # follow the same native crease all the way to the inward eave.
            part = np.array([p[i] - 0.45 * u, corner])
            if optical_span(f, part) < 0.73 or optical_span(f, q) < 0.55:
                continue
            if conflicts(q, lines, f.g):
                continue
            choices.append((optical_span(f, part) - 0.15 * abs(d @ normal(u)), q))
        if choices:
            best = max(choices, key=lambda x: x[0])[1]
            changes.append(i)
    return (best, changes) if changes else None


def layer(f, src, pool):
    lines = list(src["lines"])
    edits = []
    used = set()
    protected = protection(src)
    for candidate in pool:
        p = candidate.p
        nearby = [
            r
            for r in lines
            if r["kind"] == "valley" and evidence.near(p, np.asarray(r["points"]) * f.g, 1.04, 0.32)
        ]
        if len(nearby) > 1:
            continue
        prior = nearby[0] if nearby else None
        if prior and (prior["id"] in used or not editable(prior, protected)):
            continue
        others = [r for r in lines if r is not prior]
        q, ends = finish(f, p, others)
        if prior:
            before = np.asarray(prior["points"]) * f.g
            reversed_order = unit(before)[0] @ unit(q)[0] < 0
            q = choose_replacement(f, prior, q, pinned({**src, "lines": lines}, prior, f.g))
            if q is None:
                continue
            if reversed_order:
                ends.reverse()
        if not f.within(q) or evidence.sections(f, q)[0].sum() < 5 or conflicts(q, others, f.g):
            continue
        if prior is None:
            key = hashlib.sha256(
                np.asarray(sorted((q / f.g).round(4).tolist()), dtype="<f8").tobytes()
            ).hexdigest()[:12]
            row = dict(
                id="placed-valley-" + key,
                kind="valley",
                source="measuredValley",
                score=round(candidate.score, 6),
            )
        else:
            row = {**prior}
        coordinates = (q / f.g).round(4).tolist()
        fixed = [pt for r in lines for pt in r["points"]]
        row["points"] = [
            next((pt for pt in fixed if np.linalg.norm(np.asarray(pt) - xy) < 0.00015), xy)
            for xy in coordinates
        ]
        lines = others + [row]
        used.add(row["id"])
        edits.append(
            dict(
                method="place" if prior else "add",
                id=row["id"],
                before=prior,
                confidence=round(candidate.score, 6),
                stations=candidate.support,
                guide=candidate.source,
                ends=ends,
            )
        )
    for r in list(lines):
        if r["id"] in used or not editable(r, protected):
            continue
        locks = pinned({**src, "lines": lines}, r, f.g)
        others = [p for p in lines if p is not r]
        if f.planes is not None and not any(locks):
            proof = contrary(f, np.asarray(r["points"]) * f.g)
            if proof:
                lines = others
                edits.append(dict(method="withdraw", id=r["id"], before=r, contraryStations=proof))
                continue
        aligned = image_ends(f, r, others, locks)
        if aligned:
            q, indices = aligned
            if f.planes is not None and evidence.sections(f, q)[0].sum() < 4:
                continue
            lines = [{**r, "points": (q / f.g).round(4).tolist()} if s is r else s for s in lines]
            edits.append(dict(method="visible_outlet", id=r["id"], before=r, ends=indices))
    return {**src, "lines": lines, "valleyPlacementEdits": edits}


@lru_cache(maxsize=2)
def checkpoint(card, weights, model_hash, extractor, parent_hash):
    reg = json.loads(card)
    w = json.loads(weights)
    if (
        reg["code"] != model_hash
        or reg["weights"] != hashlib.sha256(weights).hexdigest()
        or reg["parent"] != parent_hash
        or w["extractor"] != extractor
        or w["features"] != list(evidence.FEATURES)
    ):
        raise ValueError("Valley placement release does not match its weights or parent")
    return w


def apply(photo, roof, g, graph, xyz=None, original=None):
    if graph.get("version") != parent.VERSION or graph.get("checkpointSha256") != digest(
        parent.REGISTRATION
    ):
        raise ValueError("Valley placement requires the registered v27.1 drawing")
    w = checkpoint(
        REGISTRATION.read_bytes(),
        WEIGHTS.read_bytes(),
        digest(__file__),
        digest(evidence.__file__),
        graph["checkpointSha256"],
    )
    f = evidence.Frame(photo, roof, g, xyz, original)
    pool = candidates(f, w)
    return {
        **layer(f, graph, pool),
        "reviewCrests": layer(f, graph["reviewCrests"], pool),
        "version": VERSION,
        "checkpointSha256": digest(REGISTRATION),
    }


def optical_baseline(photo, roof, g):
    from . import (
        roof_endpoint_completion,
        roof_gable_abutments,
        roof_gable_crest_alignment,
        roof_gable_eaves,
        roof_gable_terminal_bearing,
        roof_offset_gable_steps,
        roof_unseeded_ridges,
        roof_valley_weights,
    )

    graph = roof_valley_weights.predict(photo, roof, g)
    for stage in (
        roof_gable_abutments,
        roof_endpoint_completion,
        roof_gable_terminal_bearing,
        roof_offset_gable_steps,
        roof_gable_crest_alignment,
        roof_gable_eaves,
        roof_unseeded_ridges,
    ):
        graph = stage.apply(photo, roof, g, graph, None, photo)
    return parallel.apply(parent.apply(graph, None, g), None, g)


def predict(photo, roof, g):
    return apply(photo, roof, g, optical_baseline(photo, roof, g), original=photo)

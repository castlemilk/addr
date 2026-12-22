"""Trace straight intersections of pitched faces and stop where the two-sided trough ends."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Polygon

from . import roof_bend_valley_guard as prior
from . import roof_cross_gable as wing_crest
from . import roof_gable_profiles as sections
from . import roof_measured_seams as inserts
from . import roof_pitched_wings as paired
from .valley_branches import tree_scores

VERSION = "simple-gable-valleys-v43"
CARD = prior.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = prior.DIGEST
parent = prior.parent


def identity():
    return dict(
        engine=DIGEST(__file__),
        sections=DIGEST(sections.__file__),
        weights=DIGEST(WEIGHTS),
        heights=DIGEST(sections.terrain.__file__),
        wings=DIGEST(paired.__file__),
        crest=DIGEST(wing_crest.__file__),
        inserts=DIGEST(inserts.__file__),
        measuredModel=DIGEST(inserts.terrain.CARD),
        previous=DIGEST(prior.CARD),
        straight=DIGEST(parent.CARD),
    )


@lru_cache(maxsize=2)
def _load(raw, hashes):
    cfg = json.loads(raw)
    if cfg["version"] != VERSION or cfg["sha256"] != dict(hashes):
        raise ValueError("Cross-gable model differs from its registered checkpoint")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        heads = {
            name: {k[len(name) + 1 :]: f[k] for k in f if k.startswith(name + "_")}
            for name in ("native_site", "native_line", "measured_site", "measured_line")
        }
    return cfg["policy"], heads


def registered():
    prior.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def line_features(score, rise, length):
    values = [np.log1p(length), score.mean(), *np.quantile(score, [0.1, 0.25, 0.5, 0.75, 0.9])]
    for gate in (0.2, 0.4, 0.6):
        on = score >= gate
        values.extend(
            [on.mean(), max((b - a for a, b in sections.terrain.runs(on)), default=0) / len(on)]
        )
    if rise is not None:
        values.extend(
            [
                *np.quantile(rise, [0.1, 0.25, 0.5, 0.75, 0.9]),
                (rise > 0).mean(),
                (rise > 0.12).mean(),
            ]
        )
    return np.asarray(values)


def observations(profile, lines, policy, heads):
    if not lines:
        return []
    shot = [profile.stations(q["points"]) for q in lines]
    xy, axes = (np.concatenate(parts) for parts in zip(*shot, strict=True))
    native, fused, rise = profile.features(xy, axes)
    mode = "native" if fused is None else "measured"
    p = tree_scores(native if fused is None else fused, heads[mode + "_site"])
    info, pooled, i = [], [], 0
    for pts, _ in shot:
        j = i + len(pts)
        le = np.linalg.norm(pts[-1] - pts[0]) * profile.g
        h = None if rise is None else rise[i:j]
        pooled.append(line_features(p[i:j], h, le))
        info.append((le, sections.certified_run(p[i:j], h, le, policy[mode]["section"])))
        i = j
    scores = tree_scores(np.array(pooled), heads[mode + "_line"])
    if fused is None:
        optical = scores
    else:
        station = tree_scores(native, heads["native_site"])
        cuts = np.cumsum([len(pts) for pts, _ in shot])
        optical = tree_scores(
            np.stack(
                [
                    line_features(station[a:b], None, le)
                    for a, b, (le, _) in zip(np.r_[0, cuts[:-1]], cuts, info, strict=True)
                ]
            ),
            heads["native_line"],
        )
    return [
        (float(s), length, run, float(rgb))
        for s, (length, run), rgb in zip(scores, info, optical, strict=True)
    ]


def supported_points(q, a, b, length):
    p = np.asarray(q["points"])
    return (p[0] + np.array([a, b])[:, None] / length * (p[1] - p[0])).round(6).tolist()


def drain_forks(lines, g):
    valleys = [q for q in lines if q["kind"] == "valley"]
    forks = []
    for i, q in enumerate(valleys):
        for _, angle, other in sections.topology({"lines": valleys[i + 1 :]}, q, g):
            if 48 <= angle <= 132:
                a, b = np.array(q["points"]), np.array(other["points"])
                j, k = np.unravel_index(np.linalg.norm(a[:, None] - b, axis=2).argmin(), (2, 2))
                forks.append(
                    dict(
                        point=((a[j] + b[k]) / 2).round(6).tolist(),
                        arms=[q["id"], other["id"]],
                        faces=sorted(set(q["faces"]) & set(other["faces"])),
                    )
                )
    return forks


def complete(im, roof, g, field, previous, base, surface=None, *, checked=None):
    cfg, heads = registered()
    checked = prior.complete(im, roof, g, field, previous, base) if checked is None else checked
    active = {q["id"] for q in checked["lines"] if q["kind"] == "valley"}
    valleys = [q for q in previous["lines"] if q["kind"] == "valley"]
    # The straight ridge and connected face graph come from the same surface.
    profile = sections.RoofProfile(im, roof, g, surface)
    mode = "measured" if profile.height is not None else "native"
    rule = cfg[mode]
    extra = list(sections.adjacent_seams(previous, g)) if rule["fresh"] <= 1 else []
    options = valleys + extra
    facts = observations(profile, options, cfg, heads)
    by_id = {q["id"]: record for q, record in zip(options, facts, strict=True)}
    older = parent.points(base, "valley")
    lines = [q for q in previous["lines"] if q["kind"] != "valley"]
    # Review-only machine overlays must not steer a geometric decision. Older archived
    # drawings retain only classified folds and faces. Reattach compatible overlays below.
    unresolved = {}
    changes = []
    for q in valleys:
        ident = q["id"]
        score, length, run, optical = by_id[ident]
        if ident not in active:
            continue
        family = (
            "restored" if parent.aligned(np.asarray(q["points"]), older, g) < 0.68 else "incumbent"
        )
        # Each verifier independently retains every matched calibration arm. Require both
        # views to pass when both are available.
        if score < rule[family] or optical < cfg["native"][family]:
            active.remove(ident)
            changes.append(dict(line=ident, action="deferred", support=round(score, 4)))
        else:
            lines.append(q)
    # Use a fixed set of independent anchors. Restoring an arm cannot recursively promote others.
    anchors = {"lines": [q for q in valleys if q["id"] in active]}
    for i, q in enumerate(options):
        ident = q["id"]
        if ident in active:
            continue
        score, length, run, optical = by_id[ident]
        admitted = False
        if run is not None:
            a, b = run
            # Where two face boundaries meet on the same heading, keep the supported run
            # attached to the existing junction. Never bridge a gap in the middle.
            for side, angle, anchor in sections.topology(anchors, q, g):
                if angle < 159 or (a if side == 0 else length - b) > max(0.4, 1.5 * g):
                    continue
                start, end = (0, b) if side == 0 else (a, length)
                if end - start < max(1.15, 0.22 * length):
                    continue
                if score < rule["restored"] and mode == "native":
                    continue
                stop = wing_crest.eave_stop(roof, q, side, anchor, anchors, g)
                if stop is not None and mode == "native":
                    if side == 0:
                        end = min(end, stop)
                    else:
                        start = max(start, length - stop)
                a, b = start, end
                admitted = True
                break
            if not admitted and mode == "measured" and score >= rule["fresh"]:
                admitted = b - a >= max(1.4, 0.64 * length)
                if admitted:
                    a = 0 if a <= 0.45 else a
                    b = length if length - b <= 0.45 else b
        if admitted:
            p = supported_points(q, a, b, length)
            # A different face discretisation sometimes offers part of an already claimed seam.
            if (
                parent.aligned(
                    np.asarray(p), np.asarray([s["points"] for s in lines]).reshape(-1, 2, 2), g
                )
                >= 0.55
            ):
                admitted = False
            else:
                lines.append({**q, "points": p, "source": VERSION, "score": round(score, 4)})
                changes.append(
                    dict(
                        line=ident,
                        action="continued" if i < len(valleys) else "new boundary",
                        lengthM=round(b - a, 3),
                        support=round(score, 4),
                    )
                )
                unresolved.pop(ident, None)
        if i < len(valleys) and not admitted:
            unresolved[ident] = {
                **q,
                "kind": "unclassified",
                "reviewReason": "two-sided valley unresolved",
            }
    forks = drain_forks(lines, g)
    graph, repairs = wing_crest.complete(
        {**previous, "lines": lines, "visibleSeams": list(unresolved.values())},
        roof,
        profile,
        forks,
    )
    wing_rule = cfg.get("pairedGables", {})
    if mode == "measured" and not valleys and wing_rule.get("enabled"):
        proposal = paired.propose(profile, roof)
        if proposal is not None:
            candidate, x = proposal
            error, support, face, rise = wing_rule["rule"]
            if x[0] <= error and x[2] >= support and x[3] >= face and x[16] >= rise:
                graph = {**graph, **candidate, "jointLayout": "measured joined gables"}
                forks = drain_forks(graph["lines"], g)
                repairs.append(dict(source="four measured pitches", faces=len(graph["roofFaces"])))
    measured_rule = cfg.get("measuredCuts", {})
    if mode == "measured" and measured_rule.get("threshold", 2) <= 1:
        graph = inserts.apply(
            graph, roof, profile, measured_rule["threshold"], measured_rule["limit"]
        )
        forks = drain_forks(graph["lines"], g)
    if repairs:
        forks = drain_forks(graph["lines"], g)
    displayed = {q["id"] for q in graph["lines"]}
    overlays = previous.get("visibleSeams", [])
    if overlays:
        taken = displayed | {s["id"] for s in graph["visibleSeams"]}
        bands = {
            f["id"]: Polygon(f["ring"], f["holes"]).boundary.buffer(0.024 / g)
            for f in graph["roofFaces"]
        }
        compatible = []
        for s in overlays:
            owners = s.get("faces", [])
            if s["id"] in taken or len(owners) != 2 or any(f not in bands for f in owners):
                continue
            line = LineString(s["points"])
            if all(line.intersection(bands[f]).length >= 0.991 * line.length for f in owners):
                compatible.append(s)
        graph = {**graph, "visibleSeams": [*graph["visibleSeams"], *compatible]}
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
        "source": "registered heights and aerial" if mode == "measured" else "aerial",
        "heightSource": None
        if mode == "native"
        else dict(
            source=surface[3]["source"], sha256=surface[3]["heightSha256"], cellMetres=surface[2]
        ),
        "status": "straight roof creases and gable junctions",
        "gableJunctions": forks,
        "valleyChanges": changes,
        "wingRepair": repairs,
        "deferredValleys": sum(q["id"] not in displayed for q in valleys),
        "faceAudit": {
            **previous.get("faceAudit", {}),
            "uncertainBoundaries": len(graph["visibleSeams"]),
            "status": "candidate",
        },
    }


def predict(im, roof, g, surface=None):
    joint = parent.parent
    field = joint.plane.field_model.infer(im, roof, g)
    optical = joint.joins.aerial.predict(im, roof, g)
    planes = joint.plane.predict(im, roof, g, field=field)
    roles = joint.parent.parent.parent.classify(
        joint.joins.choose(im, roof, g, optical, planes, field), roof, g, field
    )
    early = joint.parent_drawing(im, roof, g, field, optical, roles)
    base = joint.complete(im, roof, g, field, early, optical)
    return complete(
        im, roof, g, field, parent.complete(im, roof, g, field, base, early), base, surface
    )

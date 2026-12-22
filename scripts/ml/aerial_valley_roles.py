"""Classify a photographed crease and rank its two junctions in the original roof frame."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon

from . import intersecting_pitch_evidence as evidence
from . import intersecting_pitch_valleys as pitches
from . import roof_terrace_steps
from .roof_shape_model import estimates
from .roof_wing_channel_geometry import key_for

VERSION = "aerial-valley-roles-v1"
MODEL = Path(__file__).parent / "data/fold-model" / VERSION


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]
    ):
        raise ValueError("The aerial valley weights do not match their registration")
    with np.load(path, allow_pickle=False) as packed:
        return card, dict(packed)


def context(roof, g, views):
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    return shape, evidence.corners(shape), [evidence.observed(view, g) for view in views]


def junction_pairs(scene, lines, g):
    """Pair a re-entrant eave or photographed fork with another actual roof junction."""
    shape, (corners, axes, reflex, _), captures = scene
    folds = (
        np.asarray(
            [q["points"] for q in lines if q["kind"] in ("hip", "ridge") and len(q["points"]) == 2],
            float,
        ).reshape(-1, 2)
        * g
    )
    internal = np.vstack([folds, *(nodes[:40] for _, nodes in captures)])
    if not len(internal):
        return np.empty((0, 2, 2))
    # Give a shared model handle priority when a photo fork lands in the same pixel.
    _, first = np.unique(np.rint(internal / 0.16), axis=0, return_index=True)
    internal = internal[np.sort(first)]
    origin, target = np.triu_indices(len(internal), 1)
    dist = np.linalg.norm(internal[target] - internal[origin], axis=1)
    short = (dist >= 0.65) & (dist <= 4.5)
    pairs = [np.stack((internal[origin[short]], internal[target[short]]), axis=1)]
    for p, axis in zip(corners[reflex], axes[reflex], strict=True):
        ray = internal - p
        length = np.linalg.norm(ray, axis=1)
        possible = (evidence.units(ray) @ axis > 0.48) & (length >= 0.65) & (length <= 16)
        ends = internal[possible]
        pairs.append(np.stack((np.broadcast_to(p, ends.shape), ends), axis=1))
    paths = np.concatenate(pairs)
    if not len(paths):
        return paths
    # The same two handles can be proposed from two eaves in the opposite order.
    keys = np.rint(paths / 0.10).astype(int)
    reverse = (keys[:, 0, 0] > keys[:, 1, 0]) | (
        (keys[:, 0, 0] == keys[:, 1, 0]) & (keys[:, 0, 1] > keys[:, 1, 1])
    )
    keys[reverse] = keys[reverse, ::-1]
    _, unique = np.unique(keys.reshape(-1, 4), axis=0, return_index=True)
    paths = paths[np.sort(unique)]
    return paths[covers(shape.buffer(0.0005), linestrings(paths))]


def step_profile(view, paths, g):
    """Compare a sustained dark trough with a one-sided lip, its shadow and both roof flanks."""
    p = (paths / g - view.origin) * view.scale
    samples = view.sample(view.gray, p, [-1.2, -0.7, -0.32, -0.15, 0, 0.15, 0.32, 0.7, 1.2], 17)
    left, centre, right = samples[:, :, :4], samples[:, :, 4, None], samples[:, :, 5:][:, :, ::-1]
    trough = np.minimum(left, right) - centre
    imbalance = left - right
    # Symmetric under swapping the two ends. A step can cast its shadow on either side.
    near = np.diff(samples, axis=2)
    bright, dark = near.max(2), -near.min(2)
    flank_changes = np.abs(left[:, :, 0] - left[:, :, 1]), np.abs(right[:, :, 0] - right[:, :, 1])
    return np.column_stack(
        (
            np.quantile(trough, 0.3, axis=1),
            np.abs(imbalance.mean(1)),
            np.abs(np.sign(imbalance).mean(1)),
            np.minimum(bright, dark).mean(1),
            np.abs(bright - dark).mean(1),
            np.minimum(*flank_changes).mean(1),
            np.maximum(*flank_changes).mean(1),
        )
    )


def features(scene, paths, views, g):
    shape, geometry, captures = scene
    chunks = []
    for start in range(0, len(paths), 128):
        chunk = paths[start : start + 128]
        base = evidence.design(chunk, geometry, shape, views, captures, g)
        bands = np.array([step_profile(v, chunk, g) for v in views])
        chunks.append(np.column_stack((base, bands.mean(0), bands.min(0))))
    return np.concatenate(chunks).astype(np.float32)


def rank(scores):
    # The third head estimates whether the valley reaches both of these particular handles.
    return (scores[:, 0] + scores[:, 2]) / 2


def crease_role(scores, band):
    """A role assessment conditional on an independently located physical crease."""
    ratio = scores[0] / max(scores[0] + scores[1], 1e-8)
    if scores[0] + scores[1] <= 0:
        return "uncertain"
    if ratio >= band[1]:
        return "valley"
    if ratio <= band[0]:
        return "terrace-step"
    return "uncertain"


def supported_spans(paths, captures):
    """Length fraction of each crease directly witnessed by one aligned run in any capture."""
    axis = evidence.units(paths[:, 1] - paths[:, 0])
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    best = np.zeros(len(paths))
    for edges, _ in captures:
        if not len(edges):
            continue
        axis_agreement = abs(axis @ evidence.units(edges[:, 1] - edges[:, 0]).T)
        d = edges[None] - paths[:, None, :1]
        along = np.einsum("nedi,ni->ned", d, axis)
        share = (
            np.minimum(length[:, None], along.max(2)) - np.maximum(0, along.min(2))
        ) / np.maximum(length[:, None], 1e-8)
        near = abs(evidence.cross(d, axis[:, None, None])).mean(2) < 0.40
        best = np.maximum(best, np.where(near & (axis_agreement > 0.95), share, 0).max(1))
    return best


def photographed_pairs(scene, views, lines, g):
    paths = junction_pairs(scene, lines, g)
    paths = paths[supported_spans(paths, scene[2]) >= 0.20]
    rims = np.concatenate(
        [(roof_terrace_steps.candidates(v) / v.scale + v.origin) * g for v in views]
    )
    rim_size = np.linalg.norm(rims[:, 1] - rims[:, 0], axis=1)
    return paths, rims[(rim_size <= 20) & (supported_spans(rims, scene[2]) >= 0.55)]


def prepare(graph, roof, g, views, weights):
    if (
        not views
        or not pitches.allowed(graph, roof, g)
        or graph.get("aerialValleyRoles")
        or graph.get("roofForm", {}).get("family") == "low-slope"
        or graph.get("roofAttachments")
        or any(
            q.get("decision") == "withheld"
            for q in graph.get("valleyContactCheck", {}).get("checks", [])
        )
        or any(
            q.get("source") in ("human", "reviewer") or q.get("heightSource")
            for q in graph["lines"]
        )
    ):
        return None
    outline = graph.get("eaveKeypoints", {})
    if outline.get("applied"):
        roof = Polygon(outline["ring"], outline.get("holes", []))
        views = [v.with_outline(roof) for v in views]
    scene = context(roof, g, views)
    if not scene[1][2].any():
        return None
    protected = set()
    for ridge in graph.get("crestContacts", {}).get("ridges", []):
        protected.update(ridge["attachedValleys"])
    old = [q for q in graph["lines"] if q["kind"] == "valley" and len(q["points"]) == 2]
    paths_m, rims_m = photographed_pairs(scene, views, graph["lines"], g)
    paths, rims = paths_m / g, rims_m / g
    current = np.asarray([q["points"] for q in old], float).reshape(-1, 2, 2)
    all_paths = np.concatenate((paths, current, rims))
    if not len(all_paths):
        return None
    x = features(scene, all_paths * g, views, g)
    scores = estimates(x, weights)
    location = {
        k.removeprefix("location_"): v for k, v in weights.items() if k.startswith("location_")
    }
    # The role head evaluates the appearance of a physical seam. The location head learned
    # on the detector's own proposals, including plausible-looking but misplaced endpoints.
    located = np.sqrt(np.clip(estimates(x, location) * scores, 0, 1))
    # Use a fitted crease for comparison even when its confirmed handles are locked.
    keep = [
        q.get("inferredFromJunctions")
        or q.get("inferredUnderCanopy")
        or q.get("reviewOnly")
        or q.get("nativeEvidence")
        or q.get("junctionOnDrawnCrest")
        or q["id"] in protected
        for q in old
    ]
    support = supported_spans(current * g, scene[2]).tolist()
    old_end = len(paths) + len(old)
    return (
        roof,
        paths,
        located[: len(paths)],
        old,
        scores[len(paths) : old_end],
        keep,
        support,
        rims,
        located[old_end:],
        len(views),
    )


def refit_free_end(graph, line, candidates, scores, previous_rank, roof, g, minimum):
    if (
        line.get("faces")
        or line.get("faceSpans")
        or graph.get("faceAudit", {}).get("status") != "needs review"
    ):
        return None
    p = np.asarray(line["points"])
    peers = [q for q in graph["lines"] if q["id"] != line["id"]]
    # Keep the outlet on its own eave. At an interior fork reattach this valley only;
    # all other branches continue to meet at the original junction.
    locked = np.array([roof.boundary.distance(Point(pt)) * g <= 0.025 for pt in p])
    if locked.all():
        return None
    best = rank(scores)
    eligible = (best >= max(minimum, previous_rank + 0.12)) & (scores[:, 0] > scores[:, 1])
    eligible &= (
        abs(evidence.units(candidates[:, 1] - candidates[:, 0]) @ evidence.units(p[1] - p[0]))
        > 0.84
    )
    for i in np.flatnonzero(eligible)[np.argsort(-best[eligible], kind="stable")]:
        q = candidates[i]
        if np.linalg.norm(q[::-1] - p, axis=1).max() < np.linalg.norm(q - p, axis=1).max():
            q = q[::-1]
        gap = np.linalg.norm(q - p, axis=1) * g
        if not 0.12 < gap.max() <= 2.0 or gap.min() > 0.20 or np.any(gap[locked] > 0.002):
            continue
        q = np.where(locked[:, None], p, q)
        if (
            pitches.conflicts(q, peers, g)
            or pitches.same_branch(
                q * g, [np.asarray(a["points"])[[0, -1]] * g for a in peers]
            ).any()
        ):
            continue
        if roof.buffer(0.0005 / g).covers(LineString(q)):
            revised = {
                **line,
                "points": q.round(6).tolist(),
                "source": "aerial valley junctions",
                "score": float(best[i]),
            }
            if "lengthM" in line:
                revised["lengthM"] = round(LineString(q).length * g, 3)
            return {
                **graph,
                "lines": [revised if a["id"] == line["id"] else a for a in graph["lines"]],
            }
    return None


def apply(graph, prepared, g, policy, weight_hash):
    if prepared is None:
        return graph
    from .roof_form_router import envelope_ok

    roof, paths, scores, old, old_scores, locked, support, rims, rim_scores, capture_count = (
        prepared
    )
    result, changes, protected_scores = graph, [], []
    review_cut = (
        policy.get("singleViewReview", policy["review"]) if capture_count == 1 else policy["review"]
    )
    add_cut = policy.get("singleViewAdd", policy["add"]) if capture_count == 1 else policy["add"]
    suggestions = []
    family = graph.get("roofForm", {}).get("family")
    reclass = {}
    for row, score, protected, span in zip(old, old_scores, locked, support, strict=True):
        valley, step, endpoints = map(float, score)
        if protected:
            if row.get("inferredFromJunctions"):
                protected_scores.append(
                    dict(
                        line=row["id"],
                        valley=valley,
                        step=step,
                        endpoints=endpoints,
                        aerialRole=crease_role(score, policy.get("roleBand", [-1, 2])),
                    )
                )
            continue
        changed = refit_free_end(
            result, row, paths, scores, (valley + endpoints) / 2, roof, g, policy["refit"]
        )
        if changed is not None:
            result = changed
            changes.append(dict(line=row["id"], action="refit"))
        elif step >= policy["step"] and step > 2 * valley and span >= 0.30:
            reclass[row["id"]] = ("terrace-step", step)
        elif valley < review_cut and span < 0.30:
            reclass[row["id"]] = ("unclassified", 1 - valley)
        elif valley < policy["review"] and span < 0.30:
            suggestions.append(
                dict(line=row["id"], action="inspect existing valley", points=row["points"])
            )

    order = np.argsort(-rank(scores), kind="stable")
    added = 0
    for i in order:
        confidence = float(rank(scores[i : i + 1])[0])
        if confidence < policy["add"] or added == 2:
            break
        if scores[i, 0] <= scores[i, 1]:
            continue
        trial = pitches.insert(result, paths[i], roof, g, confidence, family)
        if trial is not None:
            new = trial["lines"][-1]
            # A face split can snap a candidate onto its perimeter. It must still reach both
            # selected junctions within the original image resolution.
            if np.linalg.norm(np.asarray(new["points"]) - paths[i], axis=1).max() * g > max(
                g, 0.10
            ):
                continue
            if confidence < add_cut:
                proposed = [
                    np.array(q["points"]) * g
                    for q in suggestions
                    if q["action"] == "inspect proposed valley"
                ]
                if not pitches.same_branch(paths[i] * g, proposed).any():
                    suggestions.append(
                        dict(line=new["id"], action="inspect proposed valley", points=new["points"])
                    )
                    if proposed:
                        break
                continue
            result = trial
            new["source"] = "aerial valley junctions"
            changes.append(dict(line=new["id"], action="add"))
            added += 1
    if reclass:
        folds, steps, uncertain = (
            [],
            list(result.get("terraceSteps", [])),
            list(result.get("visibleSeams", [])),
        )
        for row in result["lines"]:
            if row["id"] not in reclass:
                folds.append(row)
                continue
            kind, confidence = reclass[row["id"]]
            mark = {
                **row,
                "kind": kind,
                "source": "aerial valley role",
                "score": round(confidence, 4),
                "previousKind": "valley",
            }
            if kind == "terrace-step":
                mark["boundaryState"] = (
                    "closed" if row.get("faces") or row.get("faceSpans") else "open"
                )
                steps.append(mark)
            else:
                mark.update(
                    reviewOnly=True,
                    possibleKind="valley",
                    reviewReason="Check both roof flanks. The aerial gives weak support for a continuous crease.",
                )
                uncertain.append(mark)
            changes.append(dict(line=row["id"], action=kind))
        audit = {
            **result.get("faceAudit", {}),
            "openTerraceSteps": sum(q.get("boundaryState") == "open" for q in steps),
        }
        audit["uncertainBoundaries"] = (
            audit.get("uncertainBoundaries", 0)
            + len(uncertain)
            - len(result.get("visibleSeams", []))
        )
        result = {
            **result,
            "lines": folds,
            "terraceSteps": steps,
            "visibleSeams": uncertain,
            "faceAudit": audit,
        }
    for i in np.argsort(-rim_scores[:, 1], kind="stable"):
        valley, step, _ = rim_scores[i]
        if step < policy["newStep"]:
            break
        p = rims[i]
        occupied = result["lines"] + result.get("terraceSteps", []) + result.get("visibleSeams", [])
        if (
            step <= 2 * valley
            or pitches.same_branch(
                p * g, [np.asarray(q["points"])[[0, -1]] * g for q in occupied]
            ).any()
        ):
            continue
        if pitches.conflicts(p, occupied, g) or not roof.buffer(0.0005 / g).covers(LineString(p)):
            continue
        # An interior line should either coincide with a face boundary or live inside one face.
        if (
            result.get("roofFaces")
            and result.get("faceAudit", {}).get("status") != "needs review"
            and not any(
                Polygon(f["ring"], f.get("holes", [])).buffer(0.0005 / g).covers(LineString(p))
                for f in result["roofFaces"]
            )
        ):
            continue
        mark = dict(
            id="aerial-step-" + key_for(p),
            source="aerial valley role",
            kind="terrace-step",
            points=p.round(6).tolist(),
            score=round(float(step), 4),
            boundaryState="open",
        )
        steps = [*result.get("terraceSteps", []), mark]
        result = {
            **result,
            "terraceSteps": steps,
            "faceAudit": {
                **result["faceAudit"],
                "openTerraceSteps": sum(q.get("boundaryState") == "open" for q in steps),
            },
        }
        changes.append(dict(line=mark["id"], action="new-step"))
        break
    if (not changes and not protected_scores and not suggestions) or (
        changes and not envelope_ok(result, roof, g)
    ):
        return graph
    return {
        **result,
        "aerialValleyRoles": dict(
            version=VERSION,
            weightsSha256=weight_hash,
            changes=changes,
            protectedJunctions=protected_scores,
            registeredAerials=capture_count,
            suggestions=suggestions,
        ),
    }


def revise(graph, roof, g, views):
    card, weights = registered()
    return apply(graph, prepare(graph, roof, g, views, weights), g, card["policy"], card["weights"])

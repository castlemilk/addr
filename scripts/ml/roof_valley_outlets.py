"""Keep photographed valley outlets and check the last part of proposed extensions."""

import json

import numpy as np

from . import roof_valley_placement as parent

VERSION = "valley-outlets-v28.1"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
evidence = parent.evidence


def at_outlet(frame, point):
    return bool(len(frame.reflex) and np.min(np.linalg.norm(frame.reflex - point, axis=1)) <= 0.20)


def supported_ends(frame, original, proposed, marks):
    """Check each endpoint against the native seam, independently of the line score."""
    old_span = parent.optical_span(frame, original)
    span = parent.optical_span(frame, proposed)
    if old_span >= 0.72 and span < old_span - 0.16:
        return original, "stronger_original_seam"
    adjusted = proposed.copy()
    reasons = []
    for i in (0, 1):
        other = 1 - i
        away, _ = parent.unit(proposed[[other, i]])
        old_away, _ = parent.unit(original[[other, i]])
        delta = proposed[i] - original[i]
        if np.linalg.norm(delta) <= 0.24:
            continue
        # The outline's inward corner and a photographed seam identify a
        # drain outlet even when the earlier survey has a registration offset.
        if at_outlet(frame, original[i]):
            tip = np.array([original[i] - 0.95 * old_away, original[i]])
            if parent.optical_span(frame, tip) >= 0.70:
                adjusted[i] = original[i]
                reasons.append("visible_outlet")
                continue
        reach = delta @ away
        if reach <= 0.40 or marks[i] == "concave_eave":
            continue
        # Use the old stop distance on the measured centreline when the part
        # being added has neither continuous native imagery nor terminal support.
        prior_stop = proposed[i] - reach * away
        extra = np.array([prior_stop - 0.23 * away, proposed[i]])
        tip_support = parent.optical_span(frame, extra)
        if tip_support >= 0.56:
            continue
        last = proposed[i] - np.array([0.21, 0.44])[:, None] * away
        if marks[i] == "joined" and parent.stations(frame, last, away).all():
            continue
        adjusted[i] = prior_stop
        reasons.append("extension_unconfirmed")
    if not reasons:
        return proposed, None
    _, length = parent.unit(adjusted)
    if length <= 0.9 or not frame.within(adjusted):
        return original, "original_endpoints"
    active, _, _, _, _ = evidence.sections(frame, adjusted)
    if active.sum() < 5 or parent.optical_span(frame, adjusted) + 0.16 < max(old_span, span):
        return original, "original_endpoints"
    return adjusted, "+".join(sorted(set(reasons)))


def layer(frame, graph):
    edits = []
    lines = {r["id"]: r for r in graph["lines"]}
    changed = {e["id"] for e in graph.get("valleyPlacementEdits", [])}
    for edit in graph.get("valleyPlacementEdits", []):
        if edit["method"] != "place":
            continue
        row = lines[edit["id"]]
        original = np.asarray(edit["before"]["points"]) * frame.g
        proposed = np.asarray(row["points"]) * frame.g
        adjusted, reason = supported_ends(frame, original, proposed, edit["ends"])
        if reason is None or np.allclose(adjusted, proposed):
            continue
        reverting = np.array_equal(adjusted, original)
        others = [v for k, v in lines.items() if k != row["id"] and (k in changed or not reverting)]
        if parent.conflicts(adjusted, others, frame.g):
            continue
        # Preserve exact shared-node coordinates when a tip is kept or restored.
        points = []
        for i in (0, 1):
            if np.array_equal(adjusted[i], original[i]):
                points.append(edit["before"]["points"][i])
            elif np.array_equal(adjusted[i], proposed[i]):
                points.append(row["points"][i])
            else:
                points.append((adjusted[i] / frame.g).round(4).tolist())
        lines[row["id"]] = {**row, "points": points}
        edits.append(dict(id=row["id"], reason=reason, before=row["points"], after=points))
    return {**graph, "lines": list(lines.values()), "valleyOutletEdits": edits}


def apply(photo, roof, g, graph, xyz=None, original=None):
    card = json.loads(REGISTRATION.read_bytes())
    if (
        graph.get("version") != parent.VERSION
        or graph.get("checkpointSha256") != parent.digest(parent.REGISTRATION)
        or card["parent"] != graph["checkpointSha256"]
        or card["code"] != parent.digest(__file__)
    ):
        raise ValueError("Valley outlet checks require the registered v28 drawing")
    frame = evidence.Frame(photo, roof, g, xyz, original)
    return {
        **layer(frame, graph),
        "reviewCrests": layer(frame, graph["reviewCrests"]),
        "version": VERSION,
        "checkpointSha256": parent.digest(REGISTRATION),
    }

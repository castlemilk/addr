"""Resolve a short fold between two photographed rims on a pitched roof return."""

import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from .intersecting_pitch_evidence import cross, units
from .intersecting_pitch_valleys import allowed
from .roof_crest_contacts import crossing, move_graph, supporting_runs

VERSION = "aerial-junction-return-v2"
OPPOSITE_RIMS = "aerial-junction-return-v1"
PROFILE = Path(__file__).parent / "data/fold-model/short-return-profile-v1.json"


@cache
def profile_model():
    return json.loads(PROFILE.read_text())


def trough_strength(view, paths, offset=0.45):
    """Darkening relative to both flanks, sustained over at least 60% of the fold."""
    samples = view.sample(view.gray, paths, [-offset, 0, offset])
    dark = np.minimum(samples[:, :, 0], samples[:, :, 2]) - samples[:, :, 1]
    return np.quantile(dark, 0.40, axis=1)


def seam_features(view, paths):
    """Compare native contrast and continuity on the seam and the parallel roof beside it."""
    normal = units(paths[:, 1] - paths[:, 0])[:, ::-1] * [-1, 1]

    def signature(p):
        # Combine dark and light centres for the appearance model. Polarity varies by capture.
        z = view.profiles(p)
        return np.column_stack((np.maximum(z[:, 0], z[:, 1]), z[:, [2, 3, 4, 5, 6, 8]]))

    centre = signature(paths)
    adjacent = [signature(paths + sign * 0.70 / view.g * normal[:, None]) for sign in (-1, 1)]
    return np.column_stack((centre, centre - np.mean(adjacent, axis=0)))


def seam_scores(x, weights):
    return ((x - weights["mean"]) / weights["scale"]) @ weights["weights"] + weights["bias"]


def length(path):
    return np.linalg.norm(path[1] - path[0])


def direction(path):
    return units(path[1] - path[0])


def junctions(paths, kinds):
    incident = defaultdict(list)
    for path, kind in zip(paths, kinds, strict=True):
        for arm in (path, path[::-1]):
            incident[tuple(arm[0].round(5))].append((kind, arm))
    return incident


def returns_at(path, incident, corners, turns):
    """A convex and adjacent re-entrant eave feed two short, opposing ridge ends."""

    def arms(p, role):
        return [arm for k, arm in incident.get(tuple(p.round(5)), ()) if k == role]

    def corner(p):
        d = np.linalg.norm(corners - p, axis=1)
        i = int(d.argmin())
        return i if d[i] <= 0.30 else None

    a, c = path
    caps = [arms(a, "ridge"), arms(c, "ridge")]
    if any(len(rs) != 1 for rs in caps):
        return
    cap_a, cap_c = caps[0][0], caps[1][0]
    if (
        max(length(cap_a), length(cap_c)) > 2.0
        or length(cap_c) < 0.24
        or direction(cap_a) @ direction(cap_c) > -0.92
    ):
        return
    for incoming in arms(a, "valley"):
        inner = corner(incoming[1])
        if inner is None or turns[inner] > -0.55:
            continue
        for outer_arm in arms(c, "hip"):
            outer = corner(outer_arm[1])
            if (
                outer is None
                or turns[outer] < 0.55
                or (inner - outer) % len(corners) not in (1, len(corners) - 1)
                or direction(incoming) @ direction(outer_arm) < 0.90
            ):
                continue
            for outlet in arms(cap_c[1], "valley"):
                far = corner(outlet[1])
                if (
                    far is not None
                    and far != inner
                    and turns[far] < -0.55
                    and direction(outlet) @ direction(path) < -0.94
                ):
                    yield (cap_a, cap_c), (incoming, outer_arm), outlet


def photographed_end(cap, incoming, rim, observed):
    """A transverse observed arm and the incident crest must agree on the rim contact."""
    axial = crossing(cap, rim)
    if axial is None or np.linalg.norm(axial - cap[0]) > 0.70:
        return None
    votes = []
    for run in supporting_runs(incoming, observed, 0.58, min(1.4, 0.5 * length(incoming))):
        xy = crossing(run, rim)
        if xy is None:
            continue
        if (
            np.linalg.norm(xy - axial) <= 0.44
            and np.linalg.norm(run - xy, axis=1).min() <= 1.10
            and np.linalg.norm(rim - xy, axis=1).min() <= 0.65
        ):
            votes.append(xy)
    if not votes or np.linalg.norm(np.ptp(votes, axis=0)) > 0.30:
        return None
    return (axial + np.median(votes, axis=0)) / 2


def choose_return_handles(upper, lower, caps, arms, observed, cross_rim, view, g):
    """Compare a straight run along the photographed strip with an actual crease crossing it."""
    axis = direction(upper)
    normal = np.array([-axis[1], axis[0]])
    lower_axis = direction(lower)
    # Intersect normals from both ends with the other visible edge, allowing mild taper.
    width = cross(lower[0] - upper, lower_axis) / cross(normal, lower_axis)
    centre = upper + 0.5 * width[:, None] * normal
    contacts = [
        photographed_end(cap, arm, centre, observed) for cap, arm in zip(caps, arms, strict=True)
    ]
    options = []
    if all(p is not None for p in contacts):
        # The two ridge ends must retain their order and meet the same finite strip.
        straight = np.asarray(contacts)
        if all((cap[1] - p) @ direction(cap) >= g for cap, p in zip(caps, straight, strict=True)):
            # Keep an existing pair of shared junctions when both already land
            # within one source pixel of that crease and pass the same photo checks.
            existing = np.array([cap[0] for cap in caps])
            if np.linalg.norm(existing - straight, axis=1).max() <= min(g, view.g):
                options.append(existing)
            options.append(straight)
    options.append(cross_rim)
    native = (np.asarray(options) / g - view.origin) * view.scale
    # A broad dark band can make a diagonal joining opposite lips look like a valley.
    # Check each side within the strip as well, so a real crossing needs its own crease.
    narrow_offset = min(0.30, 0.5 * np.abs(width).mean())
    if narrow_offset < view.g:
        return None
    narrow = trough_strength(view, native, narrow_offset)
    valid = (
        (narrow >= 6)
        & (trough_strength(view, native) >= 6)
        & (seam_scores(seam_features(view, native), profile_model()) >= 0)
    )
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return None
    # Prefer the continuous direction when the contrast difference is below the
    # same six grey levels required to resolve a crease in the first place.
    best = narrow[indices].max()
    return options[next(i for i in indices if narrow[i] >= best - 6)]


def photo_fits(path, caps, arms, outlet, view, g, version):
    """Fit both connected ends on one capture, including the straight-through alternative."""
    observed = (view.segments / view.scale + view.origin) * g
    lower = supporting_runs(outlet, observed, 0.70, max(1.5, 0.48 * length(outlet)))
    for upper in supporting_runs(path, observed, 0.65, 0.50 * length(path)):
        if max(np.linalg.norm(upper - p, axis=1).min() for p in path) > 0.60:
            continue
        a = photographed_end(caps[0], arms[0], upper, observed)
        if a is None:
            continue
        for rim in lower:
            axis = direction(upper)
            offsets = cross(rim - upper[0], axis)
            if (
                abs(axis @ direction(rim)) < 0.965
                or offsets.prod() <= 0
                or not max(0.18, 1.3 * g) <= abs(offsets.mean()) <= 0.90
                or length(rim) < length(upper) + 1.0
            ):
                continue
            c = photographed_end(caps[1], arms[1], rim, observed)
            if c is None or (caps[1][1] - c) @ direction(caps[1]) < g:
                continue
            fit = np.array([a, c])
            if version == OPPOSITE_RIMS:
                native = (fit / g - view.origin) * view.scale
                if (
                    trough_strength(view, native[None])[0] < 6
                    or seam_scores(seam_features(view, native[None]), profile_model())[0] < 0
                ):
                    continue
            else:
                fit = choose_return_handles(upper, rim, caps, arms, observed, fit, view, g)
            if fit is not None:
                yield fit


def loose_valley_ends(path, incident, corners, turns):
    """Find an approaching valley that stops just before a free end of this hip."""
    a, c = path
    if (
        len(incident[tuple(a.round(5))]) != 1
        or len(incident[tuple(c.round(5))]) < 2
        or np.linalg.norm(corners[:, None] - path, axis=2).min() < 0.65
    ):
        return
    for arms in incident.values():
        if len(arms) != 1 or arms[0][0] != "valley":
            continue
        arm = arms[0][1]  # From the loose tip towards the eave.
        gap = a - arm[0]
        if not 0.08 < np.linalg.norm(gap) <= 0.95 or units(gap) @ direction(arm) > -0.85:
            continue
        distances = np.linalg.norm(corners - arm[1], axis=1)
        nearby = distances.argmin()
        if distances[nearby] <= 0.30 and turns[nearby] < -0.55:
            yield arm


def independent_returns(image, roof, g, views, graph, version):
    """Use the connected-pitch layout as a local witness for a sparse RGB drawing."""
    from . import connected_pitch_model, pitch_outlet_model

    try:
        options = connected_pitch_model.options(image, roof, g, graph)
        layout = pitch_outlet_model.supported_junctions(image, roof, g, options)
    except GEOSException:
        return []
    if layout is None:
        return []
    # Only the fold hypotheses are being tested. These modelled faces have no surveyed heights.
    folds = [{k: q[k] for k in ("id", "kind", "points")} for q in layout["lines"]]
    provisional = dict(lines=folds, roofFaces=[], faceAudit={"status": "needs review"})
    checked = revise(provisional, roof, g, views, version=version)
    return [np.array(q["after"]) * g for q in checked.get("junctionReturns", {}).get("lines", [])]


def repair_loose_end(path, incident, corners, turns, witnesses, g):
    options = []
    for ordered in (path, path[::-1]):
        for approach in loose_valley_ends(ordered, incident, corners, turns):
            for witness in witnesses():
                for fit in (witness, witness[::-1]):
                    if (
                        np.linalg.norm(ordered - fit, axis=1).max() > 0.90
                        or direction(ordered) @ direction(fit) < 0.85
                    ):
                        continue
                    extension = fit[0] - approach[0]
                    if not 0 < -extension @ direction(approach) <= 1.10 or abs(
                        cross(extension, direction(approach))
                    ) > max(0.22, 1.7 * g):
                        continue
                    points = fit if ordered is path else fit[::-1]
                    options.append([*zip(path, points, strict=True), (approach[0], fit[0])])
    # Never choose between competing outlets or independent junction pairs in a loose graph.
    return options[0] if len(options) == 1 else None


def revise(graph, roof, g, views, image=None, *, version=VERSION):
    if version not in (VERSION, OPPOSITE_RIMS):
        raise ValueError("Unknown roof return version")
    if (
        not allowed(graph, roof, g)
        or not views
        or graph.get("junctionReturns")
        or graph.get("roofForm", {}).get("family") == "low-slope"
        or graph.get("roofAttachments")
        or graph.get("faceAudit", {}).get("status") == "segmented"
    ):
        return graph
    lines = graph.get("lines", [])
    if any(
        q.get("source") in ("human", "reviewer")
        or q.get("heightSource")
        or q.get("faces")
        or q.get("faceSpans")
        or q.get("reviewOnly")
        or q.get("inferredUnderCanopy")
        for q in lines
    ):
        return graph
    indices = [
        i
        for i, q in enumerate(lines)
        if q["kind"] in ("hip", "valley", "ridge") and len(q["points"]) == 2
    ]
    kinds = [lines[i]["kind"] for i in indices]
    if kinds.count("valley") < 2 or kinds.count("ridge") < 2 or kinds.count("hip") < 2:
        return graph
    marks = graph.get("eaveKeypoints", {})
    if marks.get("applied"):
        roof = Polygon(marks["ring"], marks.get("holes", []))
    corners = np.asarray(roof.exterior.coords[:-1]) * g
    edges = units(np.roll(corners, -1, axis=0) - corners)
    turns = cross(np.roll(edges, 1, axis=0), edges) * (1 if roof.exterior.is_ccw else -1)
    if np.count_nonzero(turns < -0.55) < 2:
        return graph
    protected = set()
    for refit in graph.get("crestContacts", {}).get("ridges", []):
        protected.update([refit["ridge"], *refit["attachedValleys"]])
    result, changes = graph, []
    incident = junctions(np.array([lines[i]["points"] for i in indices]) * g, kinds)

    @cache
    def witnesses():
        return independent_returns(image, roof, g, views, graph, version)

    for index in indices:
        if result["lines"][index]["kind"] != "hip":
            continue
        path = np.array(result["lines"][index]["points"]) * g
        if not 0.75 <= length(path) <= 3.5:
            continue
        fits = []
        for ordered in (path, path[::-1]):
            for caps, arms, outlet in returns_at(ordered, incident, corners, turns):
                for view in views:
                    if len(view.segments) < 4:
                        continue
                    for fit in photo_fits(ordered, caps, arms, outlet, view, g, version):
                        fits.append(fit if ordered is path else fit[::-1])
        if fits:
            if np.linalg.norm(np.ptp(fits, axis=0), axis=1).max() > max(0.30, 2 * g):
                continue
            moves = list(zip(path, np.median(fits, axis=0), strict=True))
        else:
            if image is None:
                continue
            moves = repair_loose_end(path, incident, corners, turns, witnesses, g)
            if moves is None:
                continue
        moved = move_graph(result, roof, g, path, moves)
        if moved is None or any(
            a["points"] != b["points"]
            for a, b in zip(result["lines"], moved["lines"], strict=True)
            if a["id"] in protected
        ):
            continue
        line = moved["lines"][index]
        changes.append(
            dict(
                line=line["id"],
                previousKind="hip",
                before=result["lines"][index]["points"],
                after=line["points"],
            )
        )
        line.pop("aerialSupport", None)  # This score described the earlier hip.
        moved["lines"][index] = {
            **line,
            "kind": "valley",
            "source": "photographed roof return",
            "inferredFromJunctions": True,
        }
        protected.add(line["id"])
        result = moved
        incident = junctions(
            np.array([result["lines"][i]["points"] for i in indices]) * g,
            [result["lines"][i]["kind"] for i in indices],
        )
    return {**result, "junctionReturns": dict(version=version, lines=changes)} if changes else graph

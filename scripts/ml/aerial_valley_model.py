"""Aerial-only valley placement and rejection learned on entire surveyed roofs."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import Point

from . import aerial_roof_slopes as drainage
from . import aerial_valley_axes as detector
from . import aerial_valley_geometry as geometry
from . import roof_confirmed_wing_channels as previous
from . import roof_shape_image as maps
from .measured_valley_branches import sample
from .roof_fold_evidence import Evidence

VERSION = "aerial-valleys-v49"
CARD = previous.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = previous.DIGEST
optical = previous.previous.optical
estimate = previous.previous.parent_shape.estimates


def signature():
    return dict(
        engine=DIGEST(__file__),
        geometry=DIGEST(geometry.__file__),
        parent=DIGEST(previous.CARD),
        photoMap=DIGEST(maps.IMAGE),
        photoCrop=DIGEST(optical.IMAGE),
        endpointCode=DIGEST(detector.__file__),
        endpointWeights=DIGEST(detector.IMAGE),
        slopeCode=DIGEST(drainage.__file__),
        slopeWeights=DIGEST(drainage.IMAGE),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def heads(digest):
    if DIGEST(WEIGHTS) != digest:
        raise ValueError("Aerial valley weights changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return {
            key: {k[len(key) + 1 :]: f[k] for k in f if k.startswith(key + "_")}
            for key in ("roof", "line")
        }


def registered():
    previous.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Unregistered aerial valley model")
    return card


def observations(image, roof, g, graph, extra=()):
    obs = Evidence(image, roof, g)
    axes = detector.Field(image, roof, g)
    slopes = drainage.Field(image, roof, g)
    rows, recess = geometry.proposals(obs, graph, axes, slopes)
    rows.extend(extra)
    field = maps.Field(image, roof, g, DIGEST(maps.IMAGE))
    rect = roof.minimum_rotated_rectangle
    lengths = np.linalg.norm(np.diff(np.asarray(rect.exterior.coords), axis=0), axis=1) * g
    shape = roof.simplify(0.25 / g, preserve_topology=True)
    corners = np.array([p for p, _, _ in recess]).reshape(-1, 2)
    wing = np.asarray([stat[:2] for _, _, stat in recess]).reshape(-1, 2)
    counts = [sum(q["kind"] == k for q in graph["lines"]) for k in ("ridge", "hip", "valley")]
    context = np.r_[
        np.log1p(roof.area * g * g),
        roof.area / max(rect.area, 1e-7),
        roof.area / max(roof.convex_hull.area, 1e-7),
        lengths.min(),
        lengths.max(),
        len(shape.exterior.coords) - 1,
        len(shape.interiors),
        len(recess),
        (wing[:, 0] > 1.4).sum(),
        (wing[:, 0] > 3.0).sum(),
        wing[:, 0].max(initial=0),
        len(graph["roofFaces"]),
        counts,
        len(graph.get("apexes", [])),
        field.form,
        np.log1p(field.mass),
        np.quantile(field.maps[:, field.mask], (0.7, 0.92, 0.99), axis=1).ravel()
        if field.mask.any()
        else np.zeros(9),
    ]
    context = np.r_[
        context, axes.form, np.max(axes.maps, axis=(1, 2)), np.log1p((axes.maps**3).sum((1, 2)))
    ]
    context = np.r_[
        context,
        np.max(slopes.seams, axis=(1, 2)),
        np.log1p((slopes.seams**3).sum((1, 2))),
        np.abs(slopes.slope[:, slopes.mask]).mean(1) if slopes.mask.any() else np.zeros(2),
    ]
    if not rows:
        return rows, context, np.empty((0, 0))
    p = np.array([r["points"] for r in rows])
    v = p[:, 1] - p[:, 0]
    size = np.linalg.norm(v, axis=1).clip(1e-5)
    axis = v / size[:, None]
    n = axis[:, ::-1] * [-1, 1]
    xy = p[:, :1] + v[:, None, :] * np.linspace(0.06, 0.94, 17)[None, :, None]
    native = obs.matrix(p)
    mapcols = []
    for heat in field.maps:
        at = (xy - field.origin) / field.step
        c = sample(heat, at)
        shift = n[:, None, :] * 0.75 / (g * field.step)
        outer = (sample(heat, at + shift) + sample(heat, at - shift)) / 2
        mapcols.extend(
            (
                c.mean(1),
                np.quantile(c, 0.18, axis=1),
                np.quantile(c, 0.85, axis=1),
                (c - outer).mean(1),
                c[:, :5].mean(1),
                c[:, -5:].mean(1),
            )
        )
    at = (xy - axes.origin) / (2 * axes.step)
    for heat in axes.maps:
        val = sample(heat, at)
        shift = n[:, None, :] * 0.65 / (g * axes.step * 2)
        outer = (sample(heat, at - shift) + sample(heat, at + shift)) / 2
        mapcols.extend(
            [
                val.mean(1),
                np.quantile(val, 0.18, axis=1),
                (val - outer).mean(1),
                val[:, 6:11].max(1),
            ]
        )
    for role in (0, 1):
        choices = list(axes.lines(role, 20))
        if choices:
            other = np.array([q for q, _ in choices])
            diff = (
                np.minimum(
                    np.linalg.norm(p[:, None] - other, axis=-1).max(-1),
                    np.linalg.norm(p[:, None] - other[:, ::-1], axis=-1).max(-1),
                )
                * g
            )
            nearest = diff.argmin(1)
            conf = np.array([score for _, score in choices])
            mapcols.extend(
                [diff.min(1), conf[nearest], (np.exp(-0.5 * (diff / 0.9) ** 2) * conf).max(1)]
            )
        else:
            mapcols.extend([np.full(len(p), 30.0), np.zeros(len(p)), np.zeros(len(p))])
    for r, vs, cs in zip(
        rows, sample(axes.maps[2], at).mean(1), sample(axes.maps[3], at).mean(1), strict=True
    ):
        r["contrary"] = float(cs - vs)
    photo = optical.predict(optical.Crops(image, roof, g).patches(p), DIGEST(optical.IMAGE))
    physical = slopes.profiles(p)
    for r, evidence in zip(rows, physical, strict=True):
        r["drainage"] = float((evidence[3] + evidence[7] + evidence[11]) / 3)
        r["seamBalance"] = float(evidence[12] - evidence[14])
    eaved = np.array([[roof.boundary.distance(Point(q)) * g for q in path] for path in p])
    nodes = np.array([pt for q in graph["lines"] for pt in q["points"]]).reshape(-1, 2)
    corner_dist = (
        np.linalg.norm(p[:, :, None] - corners, axis=3) * g
        if len(corners)
        else np.full((len(p), 2, 1), 30.0)
    )
    closest = corner_dist.reshape(len(p), -1).argmin(1)
    end = closest // max(1, len(corners))
    ci = closest % max(1, len(corners))
    i = np.arange(len(p))
    direction = axis * (1 - 2 * end[:, None])
    stats = np.array([r[2] for r in recess])[ci] if recess else np.zeros((len(p), 12))
    align = (
        np.sum(direction * np.array([r[1] for r in recess])[ci], axis=1)
        if recess
        else np.zeros(len(p))
    )
    node_dist = (
        np.linalg.norm(p[:, :, None] - nodes, axis=3).min(2) * g
        if len(nodes)
        else np.full((len(p), 2), 40.0)
    )
    flags = np.asarray([[s in r["sources"] for s in geometry.SOURCES] for r in rows])
    centres = p.mean(1)
    diff = centres[:, None] - centres[None]
    parallel = np.abs(axis @ axis.T) > np.cos(np.deg2rad(12))
    across = np.abs(np.einsum("ijk,ik->ij", diff, n)) * g
    overlap = (size[:, None] + size[None]) / 2 - np.abs(np.einsum("ijk,ik->ij", diff, axis))
    near = parallel & (across < 0.50) & (overlap > 0.58 * np.maximum(size[:, None], size[None]))
    np.fill_diagonal(near, False)
    # Artificial training offsets must never vote for another candidate.
    if extra:
        near[:, -len(extra) :] = False
    agreement = (near.astype(np.float32) @ flags.astype(np.float32)).clip(0, 2)
    x = np.column_stack(
        [
            native,
            *mapcols,
            photo,
            physical,
            size * g,
            eaved.min(1),
            eaved.max(1),
            corner_dist.min((1, 2)),
            align,
            stats,
            node_dist.min(1),
            node_dist.max(1),
            eaved[i, 1 - end],
            flags,
            agreement,
            np.broadcast_to(context, (len(rows), len(context))),
        ]
    )
    return rows, context, np.nan_to_num(x)


def probabilities(roof_x, line_x, weights):
    form = estimate([roof_x], weights["roof"])[0]
    line = estimate(line_x, weights["line"]) if len(line_x) else np.empty((0, 3))
    return form, line


def rank(form, line):
    # Preserve the line direction and settle competing endpoints with the learned whole-line score.
    return (
        (0.71 * line[:, 0] + 0.29 * line[:, 2]) * (1 - 0.48 * line[:, 1]) * (0.48 + 0.52 * form[0])
    )


def drawing_scores(rows, form, probabilities):
    values = rank(form, probabilities)
    for i, row in enumerate(rows):
        dip = row.get("drainage", 0.0)
        contrast = row.get("seamBalance", 0.0)
        # Only the two predicted plane gradients supply a direction of drainage.
        # Edge contrast alone also fires on raised seams and shadows.
        support = 1.0 + 0.20 * np.tanh(3.0 * dip + contrast)
        values[i] *= support
        if row.get("change") and (dip < 0.025 or contrast < -0.15):
            values[i] = 0
    return values


def family(row):
    if row.get("change"):
        return "relabel"
    sources = row["sources"]
    if any(k in sources for k in ("skeleton", "wing", "ridge-end")):
        return "eave"
    if "plane boundary" in sources or "opposing slopes" in sources:
        return "plane"
    return "image"


def accepted_scores(rows, form, prob, policy):
    scores = drawing_scores(rows, form, prob)
    for i, r in enumerate(rows):
        if scores[i] < policy.get("byFamily", {}).get(family(r), policy["add"]):
            scores[i] = -1
    return scores


def removals(rows, form, scores, policy):
    return [
        r["uid"]
        for r, s in zip(rows, scores, strict=True)
        if r["uid"]
        and (
            (form[1] >= policy["simple"] and form[0] <= policy["anyMax"] and s <= policy["remove"])
            or (s <= policy["contraryCut"] and r["contrary"] >= policy["contrary"])
        )
    ]


def revise_graph(graph, roof, g, rows, form, prob, policy):
    new = graph
    changes = []
    offers = accepted_scores(rows, form, prob, policy)
    withheld = removals(rows, form, rank(form, prob), policy)
    if withheld:
        new = {**graph, "lines": [q for q in graph["lines"] if q["id"] not in withheld]}
        for uid in withheld:
            changes.append(dict(action="withhold", lineId=uid))
    added = 0
    for i in np.argsort(-offers, kind="stable"):
        if offers[i] < 0 or form[0] < policy["anyMin"]:
            break
        row = rows[i]
        if row["uid"] is not None:
            continue
        after = geometry.attach(new, row, roof, g, offers[i])
        if after is None or not previous.previous.valid(after, roof, g):
            continue
        new = after
        added += 1
        if row.get("change"):
            changes.append(dict(action="relabel", lineId=row["change"], sources=row["sources"]))
        else:
            changes.append(
                dict(action="add", lineId=new["lines"][-1]["id"], sources=row["sources"])
            )
        if added == policy["maxAdds"]:
            break
    if withheld:
        hidden = [
            {
                **q,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewReason": "aerial simple-roof check",
            }
            for q in graph["lines"]
            if q["id"] in withheld
        ]
        new = {**new, "visibleSeams": [*new.get("visibleSeams", []), *hidden]}
    return new, changes


def revise(image, roof, g, graph, card=None):
    card = registered() if card is None else card
    rows, root, x = observations(image, roof, g, graph)
    form, prob = probabilities(root, x, heads(card["sha256"]["weights"]))
    new, actions = revise_graph(graph, roof, g, rows, form, prob, card["policy"])
    return {
        **new,
        "aerialValleyChanges": actions,
        "aerialValleyForm": dict(
            anyValley=round(float(form[0]), 4), simpleRoof=round(float(form[1]), 4)
        ),
        "version": VERSION,
        "source": "aerial",
        "checkpointSha256": DIGEST(CARD),
    }


def predict(image, roof, g):
    return revise(image, roof, g, previous.predict(image, roof, g))


def complete(image, roof, g, field, previous_graph, base, surface=None):
    if surface is not None:
        raise ValueError("The aerial model only accepts original photographs and outlines")
    return revise(image, roof, g, previous.complete(image, roof, g, field, previous_graph, base))

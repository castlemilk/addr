"""Use a photographed valley as a reference for adjacent bays, or a re-entrant eave for a short branch."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np

from . import first_valley_junctions as first
from .adjacent_crest_valleys import offset
from .intersecting_pitch_evidence import units
from .roof_shape_model import estimates

VERSION = "valley-selection-v1"
MODEL = Path(first.MODEL).with_name(VERSION)
EMPTY = first.EMPTY


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if card["version"] != VERSION:
        raise ValueError("Invalid valley selection version")
    heads = {}
    for kind, sha in card["weights"].items():
        path = MODEL.with_name(card.get("weightFiles", {}).get(kind, f"{VERSION}-{kind}.npz"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Valley selection weights changed")
        with np.load(path, allow_pickle=False) as f:
            heads[kind] = dict(f)
    return card, heads


def matched_direction(paths, seed):
    axis = units(seed[1] - seed[0])
    return abs(units(paths[:, 1] - paths[:, 0]) @ axis) > 0.993


def bay_options(seed, paths, features, native):
    """Trace repetitions of the seed's illumination polarity, bounded by two opposite folds."""
    if not len(paths) or not len(native):
        return EMPTY, []
    mask = (features[:, -6] == 0) & matched_direction(paths, seed)
    p, f = paths[mask], features[mask]
    native = native[matched_direction(native, seed)]
    if len(f) < 5 or not len(native):
        return EMPTY, []
    # Every location is in the normal direction used to sample the signed profile.
    n = f[0, 2:4]
    centre = seed.mean(0)
    dist = (p.mean(1) - centre) @ n
    index = np.argsort(dist)
    p, f, dist = p[index], f[index], dist[index]
    nearest = int(np.argmin(abs(dist)))
    if offset(seed, p[nearest]) > 1.15:
        return EMPTY, []
    sign = np.sign(f[nearest, 10])
    same = np.flatnonzero(np.sign(f[:, 10]) == sign)
    opposite = np.sign(f[:, 10]) == -sign
    if len(same) < 2 or opposite.sum() < 2:
        return EMPTY, []
    usual = np.median(abs(f[opposite, 10]))
    # Transfer only continuous source creases. The fitted eave endpoints must stay in this bay.
    result, x = [], []
    for i in same:
        if abs(dist[i]) < 1.45:
            continue
        left = np.flatnonzero(opposite & (dist < dist[i]))
        right = np.flatnonzero(opposite & (dist > dist[i]))
        if not len(left) or not len(right):
            continue
        a, b = left[-1], right[0]
        w0, w1 = dist[i] - dist[a], dist[b] - dist[i]
        weak, strong = np.sort(abs(f[[a, b], 10]))
        if min(w0, w1) < 0.85 or max(w0, w1) > 17:
            continue
        # A second mark with the same polarity before an opposite return often means texture.
        if np.sum((dist[same] > dist[a]) & (dist[same] < dist[b])) != 1:
            continue
        # The optical profile integrates the whole bay; snap it to a photographed full-width edge.
        close = np.linalg.norm(native.mean(1) - p[i].mean(0), axis=1) <= 1.45
        if not close.any():
            continue
        edges = native[close]
        target = p[i]
        axis = units(seed[1] - seed[0])
        # Both gutters must join the same two parallel eave runs. Matching photographic
        # polarity alone can connect a different wing or the metal sheets around a skylight.
        if max(abs(np.sort(target @ axis) - np.sort(seed @ axis))) > 0.90:
            continue
        error = np.array([offset(q, target) for q in edges])
        k = int(error.argmin())
        if error[k] > 1:
            continue
        sig = [9, 15, 18, 22, 23, 25, 30, 31, 33, 38, 39, 41, 46, 47, 49]
        x.append(
            np.r_[
                min(w0, w1),
                max(w0, w1),
                min(w0, w1) / max(w0, w1),
                weak,
                strong,
                weak / max(usual, 0.1),
                usual,
                f[i, 9],
                min(f[i, 9], f[nearest, 9]) / max(f[i, 9], f[nearest, 9], 0.1),
                f[i, 0],
                f[i, 1],
                len(same),
                error[k],
                abs(dist[i]),
                abs(f[i, 17] - f[nearest, 17]),
                f[i, sig],
                abs(f[i, sig] - f[nearest, sig]),
            ]
        )
        result.append(edges[k])
    return np.asarray(result).reshape(-1, 2, 2), x


def bank_symmetry(x):
    x = np.asarray(x)
    return np.sqrt(np.clip(x[:, 2], 0, 1) * np.clip(x[:, 5], 0, 1))


def junction_options(bank):
    """A wing outlet is physically anchored at the concave eave; its other end lies inside."""
    p, x = bank["p"], bank["x"]
    if not len(p):
        return EMPTY, []
    keep = (
        ~bank["through"].astype(bool)
        & (x[:, 5] <= 0.56)
        & (x[:, 1] > 0.85)
        & (x[:, 0] <= 13)
        & (x[:, 11] >= 0.46)
    )
    ids = np.flatnonzero(keep)
    if not len(ids):
        return EMPTY, []
    paths = p[ids]
    # Count independent paths starting at this outlet, and optical agreement relative to its siblings.
    a = np.linalg.norm(paths[:, None, :, None] - paths[None, :, None, :], axis=-1)
    near = a.min((2, 3)) < 0.55
    local = []
    for j, i in enumerate(ids):
        group = x[ids[near[j]]]
        local.append(
            np.r_[
                x[i],
                len(group),
                x[i, 11] - group[:, 11].mean(),
                x[i, 9] - np.median(group[:, 9]),
                x[i, 68] - group[:, 68].mean(),
                x[i, 0] / max(0.1, group[:, 0].max()),
            ]
        )
    return paths, local


def select(graph, roof, g, bank, *, settings=None, second=None):
    if graph.get("valleySelection"):
        return graph
    trace = graph.get("firstValleyJunction", {})
    if (
        not trace
        or graph.get("heightSource")
        or graph.get("roof_line_edits")
        or graph.get("geometry_reviewed")
        or graph.get("roofAttachments")
        or any(q.get("source") in ("human", "reviewer") for q in graph["lines"])
    ):
        return graph
    card, heads = registered() if settings is None else settings
    nominal = trace.get("nomination")
    seeds = [
        np.array(q["points"]) * g
        for q in trace["added"]
        if q["kind"]
        in (
            "drain between paired crests",
            "across eaves",
            "between photographed crests",
            "parallel roof bay",
        )
    ]
    options = []
    for seed in seeds:
        paths, x = bay_options(
            seed, bank["bay"], bank["bf"], bank["p"][bank["through"].astype(bool)]
        )
        if len(x):
            values = estimates(x, heads["bay"])[:, 0]
            evidence = np.asarray(x)
            band = card.get("rectangularBank", {})
            physical = bank_symmetry(evidence)
            for i, (s, p) in enumerate(zip(values, paths, strict=True)):
                if s >= card["threshold"]["bay"]:
                    options.append((s, p, "bay"))
                elif (
                    trace.get("crestPair")
                    and evidence[i, 10] >= band.get("minimumFill", 2)
                    and physical[i] >= band.get("cut", 1.01)
                ):
                    options.append((physical[i], p, "bay"))
    if nominal and nominal["kind"] == "eave to junction":
        paths, x = junction_options(bank)
        ix = [i for i, p in enumerate(paths) if offset(p, np.array(nominal["points"]) * g) < 0.12]
        if ix:
            s = float(estimates([x[ix[0]]], heads["junction"])[0, 0])
            if s >= card["threshold"]["junction"]:
                options.append((s, paths[ix[0]], "junction"))
            elif second is not None and "repeatedJunction" in card:
                alternate, alternate_bank = second
                tolerance = card["repeatedJunction"]["endpointToleranceM"]
                stable = [
                    q
                    for q in alternate.get("firstValleyJunction", {}).get("review", [])
                    if q["kind"] == "eave to junction"
                    and offset(paths[ix[0]], np.asarray(q["points"]) * g) <= tolerance
                ]
                other_paths, other_features = junction_options(alternate_bank)
                rescored = [
                    j for j, q in enumerate(other_paths) if offset(q, paths[ix[0]]) <= tolerance
                ]
                if stable and rescored:
                    confidence = float(
                        estimates([other_features[j] for j in rescored], heads["junction"])[
                            :, 0
                        ].max()
                    )
                    if max(s, confidence) >= card["repeatedJunction"]["minimumScore"]:
                        options.append(
                            (max(s, confidence), paths[ix[0]], "stable eave to junction")
                        )
    updates = []
    result = graph
    for score, path, kind in sorted(options, key=lambda v: -v[0]):
        updated = first.insert(result, path / g, roof, g, float(score))
        if updated is None:
            continue
        line = updated["lines"][-1]
        updates.append(
            dict(id=line["id"], kind=kind, points=line["points"], score=round(float(score), 5))
        )
        result = updated
    if updates:
        trace = dict(trace)
        used = [np.asarray(q["points"]) * g for q in updates]
        trace["review"] = [
            q
            for q in trace["review"]
            if all(offset(np.asarray(q["points"]) * g, p) > 0.5 for p in used)
        ]
        if nominal and any(offset(np.asarray(nominal["points"]) * g, p) < 0.5 for p in used):
            trace.pop("nomination")
    return {
        **result,
        "firstValleyJunction": trace,
        "valleySelection": dict(version=VERSION, added=updates),
    }


def drawing(parent, photo, roof, g, bank=None, *, lock_eave=False):
    """Refit a canopy-clipped eave only on an open graph, preserving its existing observed folds."""
    from shapely.geometry import LineString, Polygon

    from . import canopy_eave_continuation as canopy

    if not first.eligible(parent, roof, g):
        return parent
    roof = first.active(roof, parent)
    if bank is None:
        bank = first.observations(photo, roof, g)
    card, *heads = first.registered()
    previous = first.drawing(parent, roof, g, bank, card, heads)
    if lock_eave or previous.get("roofFaces") or parent.get("eaveKeypoints", {}).get("applied"):
        return select(previous, roof, g, bank)
    proposal = canopy.propose(photo, roof, g)
    policy, _ = registered()
    if (
        proposal is None
        or proposal["crossedMaterialShare"] < policy["canopy"]["minimumCrossedMaterial"]
    ):
        return select(previous, roof, g, bank)
    candidate = Polygon(proposal["ring"], proposal["holes"])
    if not all(
        candidate.buffer(0.08 / g).covers(LineString(q["points"])) for q in previous["lines"]
    ):
        return select(previous, roof, g, bank)
    other = first.observations(photo, candidate, g)
    redrawn = first.drawing(parent, candidate, g, other, card, heads)
    # Existing folds retain their source geometry. A reconstructed eave can corroborate a
    # previous outlet only when the newly ranked short list independently finds it again.
    result = select(previous, candidate, g, bank, second=(redrawn, other))
    from .roof_eave_keypoints import locate

    corners = locate(photo, candidate, g)
    # Only reuse keypoints when they belong to this exact perimeter.
    details = (
        {q["vertex"]: q for q in corners["corners"]} if corners and not corners["moved"] else {}
    )
    marks = []
    for i, q in enumerate(proposal["ring"]):
        mark = dict(
            details.get(i, dict(vertex=i, point=q, original=q, kind="outside", status="uncertain"))
        )
        if np.linalg.norm(np.asarray(q) - proposal["apex"]) * g < 0.1:
            mark["status"] = "inferred"
        marks.append(mark)
    return {
        **result,
        "eaveKeypoints": dict(
            version=canopy.VERSION,
            applied=True,
            ring=proposal["ring"],
            holes=proposal["holes"],
            corners=marks,
            inferredSpans=proposal["inferredSpans"],
            moved=[],
        ),
        "canopyEave": proposal,
    }


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    from . import roof_form_router

    if include_wing_spans != "selected-valleys":
        return first.for_scene(
            root, scene, photo, roof, g, graph, include_wing_spans=include_wing_spans, **options
        )
    parent = roof_form_router.for_scene(
        root, scene, photo, roof, g, graph, include_wing_spans="paired-valleys", **options
    )
    return drawing(parent, photo, roof, g, lock_eave=bool(options.get("lock_eave")))

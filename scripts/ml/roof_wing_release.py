"""Score roof-wing geometry against the aerial and partition existing faces at supported creases."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from . import roof_wing_axes as geometry
from . import roof_wing_extension as extension
from .valley_branches import probabilities

parent = geometry.parent
VERSION = "roof-wing-axes-v33"
CARD = parent.CARD.with_name(VERSION + ".json")
CORE_CARD = CARD.with_name(VERSION + "-core.json")
EXTENSION_WEIGHTS = CARD.with_name(VERSION + "-full-ridge.npz")
FILES = {k: CARD.with_name(VERSION + "-" + k + ".npz") for k in geometry.KINDS}
digest = parent.digest


def inputs(k, options, *, context=False, g=1.0):
    x = np.array([r["x"] for r in options], dtype=np.float32)
    if k != "apex" and len(x):
        # The previous line's assigned type must not teach the new selector its answer.
        x[:, 21:24] = 0
    if not context or not len(x) or k == "apex":
        return x
    points = np.asarray([r["points"] for r in options]) * g
    v = points[:, 1] - points[:, 0]
    length = np.linalg.norm(v, axis=1)
    direction = v / np.maximum(length[:, None], 1e-8)
    mid = points.mean(1)
    eligible = ~np.asarray([r["occupied"] for r in options])
    context_rows = []
    for i in range(len(options)):
        if k == "valley":
            # A valley drains to a particular re-entrant eave. Compare visually
            # plausible routes ending there instead of mixing unrelated outlets.
            peer = np.linalg.norm(points[:, 0] - points[i, 0], axis=1) < 0.42
            strength = x[:, [15, 20, 27, 28, 29, 32]]
        else:
            u = direction[i]
            normal = np.array([-u[1], u[0]])
            peer = (abs(direction @ u) > 0.97) & (abs((mid - mid[i]) @ normal) < 0.68)
            strength = x[:, [18, 25, 27, 28, 29, 32]]
        peer &= eligible
        peer[i] = True
        a = strength[peer]
        lengths = length[peer]
        context_rows.append(
            np.r_[
                length[i] / max(lengths.max(), 1e-6),
                x[i, 1] / max(x[i, 0], 0.1),
                x[i, 1] / max(length[i], 0.1),
                length[i] / max(x[i, 0], 0.1),
                np.log1p(peer.sum()),
                strength[i] - a.mean(0),
                strength[i] - a.max(0),
                (strength[i] >= a).mean(0),
            ]
        )
    return np.column_stack([x, context_rows]).astype(np.float32)


def ranked(k, options, scores, g, limit=4):
    """One ranked alternative per physical location, including candidates already occupied by v32."""
    if not options:
        return []
    points = np.asarray([r["points"] for r in options])
    scores = np.asarray(scores)
    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        if options[i]["occupied"]:
            continue
        q = points[i]
        if chosen:
            others = points[chosen]
            if k == "apex":
                conflict = (np.linalg.norm(others - q, axis=1) * g <= 0.70).any()
            else:
                conflict = parent.coincide(q, others, g) or any(
                    parent.coincide(p, q[None], g) for p in others
                )
            if conflict:
                continue
        chosen.append(int(i))
        if len(chosen) == limit:
            break
    return chosen


def choose(score, rule, rank, runner):
    # Margin only compares the top distinct alternatives on the same roof.
    return (
        rank < rule["limit"]
        and score >= rule["minimum"]
        and (rule["margin"] == 0 or rank == 0 and score - runner >= rule["margin"])
    )


def close_faces(roof, faces, added, g):
    """Refine each old face independently. An open crease cannot manufacture a closed face."""
    walls = unary_union([f.boundary for f in faces])
    lines = [LineString(p) for p in added]
    cuts = []
    for i, arr in enumerate(added):
        pts = np.asarray(arr, dtype=float).copy()
        other = unary_union([walls, *[line for j, line in enumerate(lines) if j != i]])
        for j in (0, 1):
            tip = Point(pts[j])
            target = nearest_points(tip, other)[1]
            if target.distance(tip) * g <= 0.20:
                p = np.array(target.coords[0])
                pts[j] = p + parent.trial.network.unit(p - pts[1 - j]) * 0.002 / g
        cuts.append(LineString(pts))
    out = []
    for face in faces:
        # A single short intersection at an eave cannot cut the polygon.
        relevant = [line for line in cuts if line.intersection(face).length * g >= 0.75]
        pieces = (
            parent.trial.partition(face, relevant, g, max(1.2, face.area * g * g * 0.025))
            if relevant
            else [face]
        )
        if len(pieces) > 1 and all(f.area * g * g >= 1.2 for f in pieces):
            out.extend(pieces)
        else:
            out.append(face)
    union = unary_union(out)
    if (
        union.symmetric_difference(roof).area + abs(sum(f.area for f in out) - union.area)
    ) / roof.area > 1e-6:
        raise ValueError("Roof-wing partition lost coverage or introduced overlap")
    return out


def face_graph(base, roof, g, lines, added):
    faces = [Polygon(v["ring"], v["holes"]) for v in base["roofFaces"]]
    out = close_faces(roof, faces, added, g)
    edges = [p.boundary.buffer(0.42 / g) for p in out]
    rows = []
    for r in lines:
        line = LineString(r["points"])
        ids = [
            f"face-{i + 1}"
            for i, edge in enumerate(edges)
            if line.length and line.intersection(edge).length >= 0.75 * line.length
        ]
        rows.append({**r, "faces": ids if len(ids) >= 2 else []})
    seams = []
    present = np.asarray([r["points"] for r in rows]).reshape(-1, 2, 2)
    for i, j, p in parent.trial.fold_spans(out, g):
        if np.linalg.norm(p[1] - p[0]) * g >= 0.25 and not parent.coincide(p, present, g):
            seams.append(
                dict(
                    id=f"wing-wall-{len(seams) + 1}",
                    points=p.round(6).tolist(),
                    faces=[f"face-{i + 1}", f"face-{j + 1}"],
                )
            )
    return dict(
        lines=rows,
        roofFaces=[parent.trial.face_data(p, i, g) for i, p in enumerate(out)],
        visibleSeams=seams,
        faceAudit={
            **base["faceAudit"],
            "uncertainBoundaries": len(seams),
            "openFolds": sum(not r["faces"] for r in rows),
            "status": "single_region" if len(out) == 1 else "segmented",
        },
    )


def decode(base, roof, g, bank, weights, rules):
    additions = []
    review = []
    peaks = list(base["apexes"])
    for k, options in bank.items():
        if not options:
            continue
        is_full = k == "fullRidge"
        kind = "ridge" if is_full else k
        x = (
            np.array([o["x"] for o in options])
            if is_full
            else inputs(k, options, context=rules[k].get("context", False), g=g)
        )
        scores = probabilities(x, weights[k])
        order = ranked(kind, options, scores, g, limit=5)
        for rank, i in enumerate(order):
            score = float(scores[i])
            runner = float(scores[order[1]]) if len(order) > 1 else 0.0
            accepted = choose(score, rules[k], rank, runner)
            r = dict(
                id=f"wing-{k}-{i}",
                kind=kind,
                source="fullRidgePhotographicTransects" if is_full else "pairedEavesAndAerial",
                score=round(score, 5),
            )
            if k == "apex":
                r["point"] = options[i]["points"]
            else:
                r["points"] = options[i]["points"]
                r["faces"] = []
            if accepted:
                if k == "apex":
                    peaks.append(r)
                else:
                    additions.append(r)
            elif rank < (2 if is_full else 3):
                review.append(r)
    folds = []
    for r in sorted(additions, key=lambda a: -a["score"]):
        q = np.asarray(r["points"])
        if parent.coincide(q, np.asarray([f["points"] for f in folds]), g):
            continue
        folds.append(r)
    # Show a reviewed full span once. A competing shorter ridge can still be
    # inspected independently, but should not be overlaid as a second crease.
    visible_review = []
    offered = [np.array(r["points"]) for r in folds]
    for r in sorted(review, key=lambda a: a["source"] != "fullRidgePhotographicTransects"):
        if r["kind"] != "apex":
            q = np.asarray(r["points"])
            if parent.coincide(q, np.asarray(offered), g):
                continue
            offered.append(q)
        visible_review.append(r)
    change = (
        face_graph(base, roof, g, [*base["lines"], *folds], [r["points"] for r in folds])
        if folds
        else {}
    )
    return {**base, **change, "version": VERSION, "apexes": peaks, "wingReview": visible_review}


@lru_cache(maxsize=1)
def registered(raw, core, code, generator, previous, skeleton, hashes, optics, optics_weights):
    card = json.loads(raw)
    training = json.loads(core)
    if (
        card["version"] != VERSION
        or card["core"] != digest(CORE_CARD)
        or card["extension"] != optics
        or card["extensionWeights"] != optics_weights
        or training["version"] != VERSION
        or card["code"] != code
        or training["generator"] != generator
        or training["parent"] != previous
        or training["skeleton"] != skeleton
        or training["weights"] != dict(hashes)
    ):
        raise ValueError("Roof-wing models and registration differ")
    weights = {}
    for k, p in {**FILES, "fullRidge": EXTENSION_WEIGHTS}.items():
        with np.load(p, allow_pickle=False) as w:
            weights[k] = dict(w)
    return weights, {**training["rules"], "fullRidge": card["extensionRule"]}


def config():
    return registered(
        CARD.read_bytes(),
        CORE_CARD.read_bytes(),
        digest(__file__),
        digest(geometry.__file__),
        digest(parent.CARD),
        digest(parent.trial.layouts.roof_structure.__file__),
        tuple((k, digest(p)) for k, p in FILES.items()),
        digest(extension.__file__),
        digest(EXTENSION_WEIGHTS),
    )


def compute(im, roof, g, base, settings):
    bank = geometry.measured(im, roof, g, base)
    bank["fullRidge"] = extension.candidates(im, roof, g, base)
    return {
        **decode(base, roof, g, bank, *settings),
        "checkpointSha256": digest(CARD),
    }


def predict(im, roof, g):
    return compute(im, roof, g, parent.predict(im, roof, g), config())

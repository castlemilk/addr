"""Keep full single seams and preserve supported valley junctions in the optional review drawing."""

import json

import numpy as np

from . import roof_aerial_valleys as parent

VERSION = "aerial-valleys-v29.1"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
OPTIONAL_SOURCES = {
    "aerialValleyReturn",
    "editedRoofCrestWeights",
    "learnedWingRidge",
    "pairedRidgeReturns",
    "opticalValleyNet",
}
digest = parent.digest


def full_span(layer, g):
    """An isolated alternative cannot discard the photographed end of a longer, collinear valley."""
    by_id = {r["id"]: r for r in layer["lines"]}
    keep = []
    for e in layer.get("aerialValleyEdits", ()):
        row = by_id.get(e["id"])
        if e["guide"] == "opposite_arm" and e["method"] == "place" and row:
            old = np.asarray(e["before"]["points"]) * g
            new = np.asarray(row["points"]) * g
            u, length = parent.ev.unit(old)
            v, size = parent.ev.unit(new)
            if (
                length - size > max(0.40, 0.12 * length)
                and abs(u @ v) > 0.98
                and max(abs((new - old[0]) @ parent.ev.normal(u))) < 0.32
            ):
                by_id[row["id"]] = e["before"]
                continue
        keep.append(e)
    return {**layer, "lines": list(by_id.values()), "aerialValleyEdits": keep}


def heads(lines):
    parts = [np.asarray(r["points"]) for r in lines]
    return np.array(
        [
            p
            for i, part in enumerate(parts)
            for p in part
            if any(np.min(np.linalg.norm(other - p, axis=1)) < 0.002 for other in parts[:i])
        ]
    ).reshape(-1, 2)


def locked(row, protected):
    return (
        row.get("checked")
        or row.get("humanEdited")
        or row.get("typeSource")
        or row.get("source") not in parent.guard.VALLEY_SOURCES | OPTIONAL_SOURCES
        or row["id"] in protected
    )


def ridge_to_heads(row, nodes, protected_tips, g):
    p = np.array(row["points"], float)
    out = p.copy()
    for i, point in enumerate(p):
        if any(np.linalg.norm(v - point) * g <= 0.20 for v in protected_tips):
            continue
        distances = np.linalg.norm(nodes - point, axis=1) * g
        if distances.size and 0.08 < min(distances) <= 1.25:
            out[i] = nodes[np.argmin(distances)]
    a, length = parent.ev.unit(p * g)
    b, size = parent.ev.unit(out * g)
    if np.array_equal(p, out) or a @ b < 0.987 or size < 0.82 * length:
        return None
    return {**row, "points": out.round(4).tolist(), "positionSource": "aerialValleyJunction"}


def review_junctions(auto, review, g):
    ids = {e["id"] for e in auto["aerialValleyEdits"] if e["guide"] == "shared_junction"}
    bundles = [r for r in auto["lines"] if r["id"] in ids]
    nodes = heads(bundles)
    if not len(nodes):
        return review
    # Paint each connected junction atomically. Never displace checked or surveyed lines.
    rows = list(review["lines"])
    auto_ids = {r["id"] for r in auto["lines"]}
    protected = parent.guard.pending(review)
    tips = [node["point"] for node in review.get("apexes", ())]
    tips.extend(
        p
        for r in rows
        if (
            r.get("checked")
            or r.get("humanEdited")
            or r.get("typeSource")
            or r.get("source") in ("human", "manual", "reviewer")
            or r["id"] in protected
        )
        for p in r["points"]
    )
    alternatives = []
    edits = []
    for node in nodes:
        pair = [
            r
            for r in bundles
            if np.min(np.linalg.norm(np.asarray(r["points"]) - node, axis=1)) < 0.002
        ]
        if len(pair) < 2:
            continue
        candidates = [np.asarray(r["points"]) for r in pair]
        ids = {r["id"] for r in pair}
        keep = []
        inactive = []
        moved_ridges = []
        for r in rows:
            p = np.asarray(r["points"])
            if r["id"] in ids and any(np.array_equal(p, q) for q in candidates):
                continue
            matches = r["id"] in ids or any(
                parent.seams.conflict(q, [p], g)
                or (r["kind"] == "valley" and parent.same(q * g, p * g))
                for q in candidates
            )
            if not matches:
                keep.append(r)
                continue
            if locked(r, protected) or (r["id"] in auto_ids and r["id"] not in ids):
                break
            if r["kind"] == "ridge":
                adjusted = ridge_to_heads(r, nodes, tips, g)
                if adjusted and not any(
                    parent.seams.conflict(q, [np.asarray(adjusted["points"])], g)
                    for q in candidates
                ):
                    keep.append(adjusted)
                    moved_ridges.append(dict(id=r["id"], before=r, after=adjusted))
                    continue
            if r["id"] not in ids:
                inactive.append(r)
        else:
            # Snapped optional ridges must still coexist with the other drawn folds.
            if any(
                parent.seams.conflict(
                    np.asarray(v["after"]["points"]),
                    [np.asarray(r["points"]) for r in keep if r["id"] != v["id"]],
                    g,
                )
                for v in moved_ridges
            ):
                continue
            rows = keep + pair
            alternatives.extend(inactive)
            edits.append(
                dict(
                    head=node.tolist(),
                    valleys=[r["id"] for r in pair],
                    alternatives=[r["id"] for r in inactive],
                    ridges=moved_ridges,
                )
            )
    return {
        **review,
        "lines": rows,
        "aerialAlternatives": alternatives,
        "aerialJunctionEdits": edits,
    }


def apply(base, g):
    card = json.loads(REGISTRATION.read_bytes())
    if (
        base.get("version") != parent.VERSION
        or base.get("checkpointSha256") != card["parent"]
        or card["parent"] != digest(parent.REGISTRATION)
        or card["code"] != digest(__file__)
    ):
        raise ValueError("Aerial junction drawing or model registration changed")
    auto = full_span(base, g)
    review = review_junctions(auto, full_span(base["reviewCrests"], g), g)
    return {
        **auto,
        "reviewCrests": review,
        "version": VERSION,
        "checkpointSha256": digest(REGISTRATION),
    }


def predict(photo, roof, g):
    return apply(parent.predict(photo, roof, g), g)

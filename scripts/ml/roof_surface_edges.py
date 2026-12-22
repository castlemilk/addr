"""Optional contact and exposed-edge review using aligned image strips. Never auto-accept."""

from pathlib import Path

import numpy as np

from . import roof_edge_filters as filters
from . import roof_surface_parts as old
from .roof_return_fit import tree_predict


def features(q, f):
    x, m, s = q["x"], q["context"], f["cues"]
    span = m["width"]
    fraction = m["shared"] / span
    both = x[8] * x[14] * (1 - s[0])
    return [
        *x,
        m["shared"],
        span,
        m["depth"],
        m["step"],
        m["rise"],
        m["contact"],
        m["flat"],
        m["green"],
        m["shadow"],
        m["extraCorners"],
        m["apron"],
        m["garden"],
        m["material"],
        *m["appearance"][4:16],
        *s[:14],
        # Median rim strength and continuity along the outer edge and join.
        *[s[14 + i * 24 + j] for i in range(5) for j in (0, 1, 3, 11, 20, 23)],
        min(12, f["distance"]),
        both,
        m["shared"] * both,
        both * fraction,
        min(x[18], x[20]) * both,
        min(5, m["depth"]) * both,
        both * (1 - m["green"]),
        max(m["depth"], span) / min(m["depth"], span),
        max(s[0], s[10]),
        abs(s[6] - 3.5),
        s[1] * x[14],
        s[3] * s[0],
        x[16] / max(0.5, m["depth"]),
        span * m["depth"] * fraction,
        abs(s[6] - x[16]),
        s[3] * m["shadow"],
    ]


def separated(f):
    # Persistent near-black channel, darker than BOTH roofs. A single shadow is insufficient.
    s = f["cues"]
    return s[0] >= 0.64 and s[1] > 0.42 and s[2] < 63 and s[3] > 0.32


def reason(q, f):
    x, m, s = q["x"], q["context"], f["cues"]
    if q["clearance"] not in ("clear", "remote", "ambiguous") or f["distance"] <= 1.25:
        return "neighbour"
    if separated(f) or max(m["gap"], x[15], s[10]) > 0.14:
        return "gap"
    if s[2] < 32 and (s[0] >= 0.2 or s[3] > 0.48 or s[6] > 6):
        return "obscured contact"
    # This fallback is for a distinct storey below the house. Small drops
    # are often awnings. Keep those observations separate for inspection.
    if s[6] < 3.0:
        return "low step"
    if x[8] < 0.90 or x[14] < 0.93 or x[16] < 0.85 or m["shared"] < 4 or m["green"] > 0.24:
        return "contact"
    # Compact shallow strips include awnings and patio covers, even with a clear laser drop.
    if min(m["width"], m["depth"]) < 3.45 or m["extraCorners"] > 4:
        return "shallow"
    if q["clearance"] == "ambiguous" and (
        f["distance"] < 2 or x[14] < 0.94 or x[15] > 0.01 or s[0] > 0.08 or min(x[18:21]) < 0.62
    ):
        return "ambiguous"
    if x[18] < 0.4 or x[20] < 0.62 or m["step"] < 1.2:
        return "weak edge"
    return None


def geometry(q, f):
    # Re-evaluate the actual section after a conflict elsewhere on the parent.
    # This representation can never release a close or overlapping section.
    if q["clearance"] == "ambiguous" and not reason(q, f):
        q = dict(q, clearance="remote")
    return old.features(q)


def predict(rows, weights, blend):
    if not rows:
        return np.zeros(0)
    values = []
    for transform, w in zip((geometry, features), weights, strict=True):
        x = np.asarray([transform(q, f) for q, f in rows], "f4")
        values.append(tree_predict(x, w))
    return values[0] * (1 - blend) + values[1] * blend


def select(parts, photos, values, threshold):
    candidates = [
        (float(v), i)
        for i, (q, m, v) in enumerate(zip(parts, photos, values, strict=True))
        if v >= threshold and not reason(q, m)
    ]
    return max(candidates, default=(None, None))[1]


def revise(draft, parts, photos, values, threshold):
    if draft:
        # Only adjust a draft measured by the component detector. Don't reassign
        # approved footprints or another method's proposed extension.
        if (
            draft.get("source") != "height component"
            or not draft.get("review")
            or draft.get("confirmed") is not False
        ):
            return
        for q, f in zip(parts, photos, strict=True):
            if q["part"] == draft["part"] and f["fit"] and not separated(f):
                return dict(draft, **f["fit"], revision="fitted eave")
        return
    idx = select(parts, photos, values, threshold)
    if idx is None:
        return
    q, f = parts[idx], photos[idx]
    support = "ambiguous parent" if q["clearance"] == "ambiguous" else "surface contact"
    result = dict(
        review=True,
        confirmed=False,
        source="filtered surface",
        level="unverified",
        edge=q["edge"],
        score=float(values[idx]),
        possibleUse=old.previous.roles.hint(q["context"]),
        part=q["part"],
        outline=q["outline"],
        support=support,
        wallContactM=q["context"]["shared"],
        alignmentM=q["shift"],
        clearanceM=f["distance"],
        darkFraction=f["cues"][0],
        revision="new section",
    )
    if f["fit"]:
        result.update(f["fit"])
    return result


def question(parts, photos, values, threshold):
    # Don't conflate a visible surface with the building to which it belongs.
    for i in np.argsort(-np.asarray(values)):
        if values[i] < threshold:
            break
        q, f = parts[i], photos[i]
        issue = reason(q, f)
        if issue not in ("obscured contact", "low step", "shallow") or f["distance"] <= 1.25:
            continue
        m = q["context"]
        if q["x"][8] < 0.86 or q["x"][14] < 0.86 or max(q["x"][18:21]) < 0.66 or m["green"] > 0.2:
            continue
        return dict(
            review=True,
            confirmed=False,
            source="filtered surface",
            relation="unresolved",
            edge=q["edge"],
            part=q["part"],
            reason=issue,
            score=float(values[i]),
            possibleUse=old.previous.roles.hint(m),
            darkFraction=f["cues"][0],
            stepM=f["cues"][6],
        )


def load(device="cpu"):
    from .training.reserve_surface_edges import OUT, last, read

    meta = read(OUT / "fit.json")
    file = OUT / "contact.npz"
    if (
        last.digest(file) != meta["model"]
        or last.digest(Path(__file__)) != meta["policy"]
        or last.digest(Path(filters.__file__)) != meta["filters"]
        or last.digest(last.LOCK) != meta["prior"]
    ):
        raise ValueError("Mismatched edge weights")
    with np.load(file, allow_pickle=False) as raw:
        base = old.load(device)
        return base, (base[1], dict(raw)), meta["chosen"]


def propose(p, rgb, g, models, **kw):
    base, weights, settings = models
    for key in ("neighbours", "seams"):
        if kw.get(key) is not None:
            kw[key] = tuple(kw[key])
    result = old.propose(p, rgb, g, base, **kw)
    if (
        not result
        or kw.get("protected")
        or kw.get("incomplete")
        or kw.get("scope", "footprint") != "footprint"
        or kw.get("neighbours") is None
        or kw.get("surface") is None
        or any(result.get(k) for k in ("accepted", "wallReview", "sectionReview", "separateCovers"))
    ):
        return result
    draft = result.get("footprintReview")
    if draft and draft.get("source") != "height component":
        return result
    z = old.detector.runs.wall.grid(
        rgb, g, kw["surface"], kw.get("origin", (0.0, 0.0)), kw.get("spacing", 0.5)
    )
    near = kw["neighbours"]
    seams = kw.get("seams") or ()
    parts = old.detector.detect(p, rgb, g, z, near, seams)
    if not parts:
        return result
    registered, _ = old.detector.register(p, z, g)
    photos = [filters.measure(p, rgb, registered, g, near, seams, q) for q in parts]
    values = predict(list(zip(parts, photos, strict=True)), weights, settings["blend"])
    updated = revise(draft, parts, photos, values, settings["threshold"])
    if updated:
        return dict(result, footprintReview=updated)
    if not draft:
        query = question(parts, photos, values, settings["threshold"])
        if query:
            return dict(result, sectionReview=query)
    return result

"""Read-only scoring of the footprint plus its constituent surfaces in a common frame."""

import numpy as np
from scipy.special import expit
from shapely import Polygon

from .. import roof_eave_layers as m
from .. import roof_photo_alignment as alignment
from ..roof_eave_ownership import contact
from ..roof_eave_routing import valid_photo
from ..roof_interior_valleys import logits
from . import train_eave_layers as fit
from .reserve_eave_layers import OUT, digest, read


def weights():
    meta = read(OUT / "weights.json")
    if meta["implementation"] != fit.source():
        raise ValueError("Training source changed")
    heads = {}
    for name, spec in meta["tasks"].items():
        path = OUT / (name + ".npz")
        if digest(path) != spec["sha"]:
            raise ValueError("Weights changed")
        heads[name] = dict(np.load(path))
    return heads


def probability(heads, name, x):
    return expit(logits(x, heads[name]))


def coords(p):
    return np.asarray(p.exterior.coords).tolist()


def check_frame(p, rgb, g):
    if (
        not valid_photo(rgb, g)
        or not isinstance(p, Polygon)
        or not p.is_valid
        or p.is_empty
        or p.interiors
        or len(p.exterior.coords) > 81
        or np.any(m.ccw(p) < 1)
        or np.any(m.ccw(p) >= np.array(rgb.shape[1::-1]) - 1)
    ):
        return dict(state="unavailable")
    if np.max(m.mag(np.diff(np.array(p.exterior.coords), axis=0))) * g < 1.35:
        return dict(state="unavailable")
    _, normals, lengths, b, a, delta, margin, spread = alignment.diagnostics(p, rgb, g)
    # A fit on only one parallel family cannot justify translating the full footprint.
    agree = (abs(normals @ delta - b["off"]) < 0.45) & (b["peak"] > 0.28) & (lengths > 1.35)
    pairs = (normals @ normals.T < -0.93) & agree[None, :] & agree[:, None]
    common = (
        np.linalg.norm(delta) > 0.45
        and spread < 0.60
        and margin > 0.035
        and a["opposed"]
        and pairs.any()
        and a["support"] - b["support"] > 0.12
    )
    return dict(
        state="shift" if common else "local",
        offset=delta.round(3).tolist(),
        halves=round(float(spread), 3),
        margin=round(float(margin), 4),
        support=[round(float(s["support"]), 3) for s in (b, a)],
        opposed=bool(a["opposed"]),
        opposingPairs=int(pairs.sum() / 2),
    )


def projection(p, section):
    # Clip the tentative outline to the actual input. The upper level must
    # remain one polygon, and the pieces must conserve every square pixel.
    lower = section.patch.intersection(p)
    if lower.is_empty or not isinstance(lower, Polygon) or lower.interiors:
        return
    core = p.difference(lower)
    if core.is_empty or not isinstance(core, Polygon) or core.interiors or not core.is_valid:
        return
    if abs(core.area + lower.area - p.area) > 1e-5 or core.intersection(lower).area > 1e-6:
        return
    return core, lower


def divide(p, rgb, g, heads):
    items = m.splits(p, g)
    if not items:
        return dict(n=0)
    x = m.describe(rgb, g, items)
    sheet = probability(heads, "lower", x)
    roof = probability(heads, "roof", x)
    # Geometric baseline chooses the most rectangular compact return.
    simple = np.argmax(x[:, 5] * np.minimum(1, x[:, 2] * 8))
    best = int(np.argmax(sheet))
    result = dict(
        n=len(x), score=round(float(sheet[best]), 6), material=round(float(roof[best]), 6)
    )
    for kind, i in [("simple", simple), ("proposed", best)]:
        shapes = projection(p, items[i])
        if shapes is None:
            continue
        core, lower = shapes
        result[kind] = coords(core)
        if kind == "proposed":
            result.update(
                cover=coords(lower),
                status="split" if sheet[i] >= 0.9 and roof[i] >= 0.8 else "review",
            )
    return result


def restore(p, guide, g, rgb):
    """Original unedited source may support removing an artificial cut."""
    if (
        not isinstance(guide, Polygon)
        or not guide.is_valid
        or guide.is_empty
        or guide.interiors
        or len(guide.exterior.coords) >= len(p.exterior.coords)
        or len(guide.exterior.coords) > 11
        or p.difference(guide).area * g * g > 0.01
        or p.hausdorff_distance(guide) * g > 1.5
    ):
        return
    added = guide.difference(p)
    if not 0.45 <= added.area * g * g <= min(10, p.area * g * g * 0.16):
        return
    xy = m.ccw(guide)
    if (xy < 1 / g).any() or (xy > np.array(rgb.shape[1::-1]) - 1 / g).any():
        return
    # Check both flanks near the recovered corner. A shared colour alone cannot veto a wall.
    edges = np.stack([xy, np.roll(xy, -1, axis=0)], axis=1)
    z = m.probes(rgb, edges, g)
    if (z[:, 3] > 0.12).sum() >= 2 and np.median(z[:, 60]) >= 0.4:
        return guide


def straighten(p, rgb, g, heads):
    items = m.notches(p, g)
    if not items:
        return None, None
    x = m.notch_features(rgb, g, [a for a, _ in items])
    scores = probability(heads, "straight", x)
    for i in np.argsort(-scores):
        a, q = items[i]
        if scores[i] >= 0.99:
            return q, "learned edge"
        # One V on an otherwise straight eave. Both short limbs must be oblique.
        # A squared alcove or stepped wing fails this test even with a bright gutter.
        if len(a) != 5 or x[i, 1] < 0.996 or abs(x[i, 0]) > 0.12:
            continue
        u = m.unit(a[-2] - a[1])
        arms = m.unit(np.diff(a[1:-1], axis=0))
        if not (0.25 < arms[0] @ arms[1] < 0.90 and min(arms @ u) > 0.60):
            continue
        shifts = np.arange(-10, 11) * 0.1
        paths = a[1:-1] + u[::-1] * [1, -1] * shifts[:, None, None] / g
        new = m.probes(rgb, paths[:, [0, -1]], g)
        old = m.probes(rgb, paths, g)
        j = int(np.argmax(new[:, 3] - 0.08 * abs(shifts)))
        if new[j, 3] > old[j, 3] and min(new[j, 27], new[j, 51]) > 0.18 and new[j, 60] >= 0.5:
            return q, "straight return"
    return None, None


def expand(p, rgb, g, heads, proposal):
    if not proposal:
        return None, {}
    patch = np.asarray(proposal["patch"])
    q = Polygon(proposal["q"])
    if (
        patch.shape != (4, 2)
        or not q.is_valid
        or q.interiors
        or p.difference(q).area * g * g > 0.01
    ):
        return None, {}
    section = m.Section(patch, Polygon(patch), p)
    if (
        not section.patch.is_valid
        or section.patch.symmetric_difference(q.difference(p)).area * g * g > 0.01
    ):
        return None, {}
    x = m.describe(rgb, g, [section])
    roof = float(probability(heads, "roof", x)[0])
    lower = float(probability(heads, "lower", x)[0])
    old, new, body, _ = proposal["checks"]
    info = dict(
        material=round(roof, 6),
        level=round(lower, 6),
        support=round(body, 5),
        path=proposal["kind"],
        outline=coords(q),
        patch=coords(section.patch),
    )
    # At a widening, there is roof on both sides of the old end and the proposed stop.
    # Permit the observed first turn only, never straight through to the adjacent building.
    if (
        proposal["kind"] == "turn"
        and proposal["clipped"]
        and old < 0.25
        and new < 0.25
        and body > 0.75
        and roof > 0.8
    ):
        return q, info
    if proposal["kind"] == "bay" and body > 0.65 and roof > 0.95 and new > 0.7 and lower < 0.50:
        return q, info
    return None, info


def predict(p, rgb, g, near, heads, *, proposal=None, guide=None, protected=False):
    status = check_frame(p, rgb, g)
    result = dict(frame=status, decision="unchanged", overlap=0.0)
    if status["state"] == "unavailable" or near is None or protected:
        result["decision"] = "protected" if protected else "unavailable"
        return result
    q, details = expand(p, rgb, g, heads, proposal)
    if details:
        result["evidence"] = details
    name = "partial strip" if details.get("path") == "turn" else "rear cover"
    if q is None:
        q = restore(p, guide, g, rgb)
        name = "restored corner"
    if q is None:
        q, name = straighten(p, rgb, g, heads)
    if q is not None and status["state"] == "shift":
        result["decision"] = "check alignment"
        q = None
    if q is not None:
        q, state = contact(p, q, g, near)
        if q is not None and p.difference(q).area * g * g <= 0.01:
            z = q.difference(p)
            overlap = max([z.intersection(other).area * g * g for other in near] + [0.0])
            if overlap > 1e-6:
                raise ValueError("Crossed neighbour")
            result.update(decision=name, full=coords(q), overlap=overlap)
        else:
            result["decision"] = "held " + state
            q = None
    full = q if q is not None else p
    if status["state"] != "shift":
        result["layers"] = divide(full, rgb, g, heads)
    return result

"""Optional footprint drafts from lower surface evidence. Never assign a use or owner."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_contact_profiles as profiles
from . import roof_surface_edges as parent

SOURCE = "measured cover contact"
detector = parent.old.detector


def available(result):
    if not result or any(
        result.get(k) for k in ("accepted", "footprintReview", "separateCovers", "wallReview")
    ):
        return False
    review = result.get("sectionReview")
    return not review or (
        review.get("source") == "filtered surface"
        and review.get("reason") in ("low step", "shallow")
        and review.get("confirmed") is False
        and review.get("review")
    )


def blocked(q, f, x):
    m = q["context"]
    z = q["x"]
    s = f["cues"]
    if q["clearance"] not in ("remote", "clear") or f["distance"] <= 1.25:
        return "neighbour"
    if parent.separated(f) or max(m["gap"], z[15], s[10]) > 0.14:
        return "gap"
    if s[0] > 0.32 or s[2] < 30 or m["green"] > 0.26:
        return "obscured"
    if min(m["depth"], m["width"]) < 2.1 or m["shared"] < 2.8 or m["shared"] < 0.62 * m["width"]:
        return "short join"
    # Route a coherent low cover separately from high terraces. The height
    # from the cover to its surroundings differs from the drop at the wall.
    # A single raised side can be another wall, so use the median of three.
    if not 1.5 <= s[6] < 3 or not 1.75 <= sorted(z[21:24])[1] <= 3.65:
        return "outside low-cover range"
    if s[7] > 0.55 or z[8] < 0.85 or z[14] < 0.80 or z[16] < 0.65 or x[28] < 0.66:
        return "weak contact"
    if max(z[18:21]) < 0.53 or m["extraCorners"] > 4:
        return "outer rim"
    return None


def relaxed(q, f):
    # Comparator only. Change the 3 m minimum, leave every other test in place.
    if (
        q["clearance"] not in ("clear", "remote")
        or parent.reason(q, f) != "low step"
        or f["cues"][6] < 1.5
    ):
        return False
    s = f["cues"].copy()
    s[6] = 3.0
    return parent.reason(q, dict(f, cues=s)) is None


def score(rows, models):
    base, weights, settings = models
    if not rows:
        return []
    old = parent.predict([(q, f) for q, f, _ in rows], base[1], base[2]["blend"])
    x = np.array([r[2] for r in rows], "f4")
    new = parent.tree_predict(x, weights)
    mix = settings["mix"]
    return np.column_stack([old, new, (1 - mix) * old + mix * new])


def choice(rows, values, result, threshold, mode):
    if not available(result):
        return None
    pool = []
    question = result.get("sectionReview")
    for i, ((q, f, x), v) in enumerate(zip(rows, values, strict=True)):
        if question and q["part"] != question["part"]:
            continue
        if mode == "relaxed":
            ok = relaxed(q, f)
        elif mode == "contact":
            ok = not blocked(q, f, x)
        else:
            raise ValueError("Unknown comparison")
        if ok and np.isfinite(v) and v >= threshold:
            pool.append((float(v), i))
    if not pool:
        return None
    pool.sort(reverse=True)
    v, i = pool[0]
    if mode == "contact":
        top = Polygon(rows[i][0]["part"])
        for u, k in pool[1:]:
            if (
                v - u < 0.05
                and top.intersection(Polygon(rows[k][0]["part"])).area < 0.7 * top.area
            ):
                return None
    return i


def draft(q, f, v):
    m = q["context"]
    return dict(
        review=True,
        confirmed=False,
        source=SOURCE,
        level="unverified",
        score=float(v),
        possibleUse=parent.old.previous.roles.hint(m),
        edge=q["edge"],
        part=q["part"],
        outline=q["outline"],
        alignmentM=q["shift"],
        wallContactM=m["shared"],
        clearanceM=f["distance"],
        stepM=f["cues"][6],
    )


def load(device="cpu"):
    from .training.reserve_cover_contact import OUT, PIN, bank, read

    spec = read(OUT / "fit.json")
    path = OUT / "contact.npz"
    if (
        spec["parent"] != PIN
        or bank.digest(path) != spec["weights"]
        or spec["policy"] != bank.digest(Path(__file__))
        or spec["profiles"] != bank.digest(Path(profiles.__file__))
    ):
        raise ValueError("Wrong model or profile source")
    with np.load(path, allow_pickle=False) as weights:
        return parent.load(device), dict(weights), spec["chosen"]


def decide(rows, values, result, models, mode):
    base, _, settings = models
    if mode == "relaxed":
        return choice(rows, values[:, 0], result, base[2]["threshold"], mode)
    if mode not in ("contact", "corroborated"):
        raise ValueError("Unknown comparison")
    i = choice(rows, values[:, 2], result, settings["threshold"], "contact")
    # A separate, conservative trial retains the parent's minimum score.
    if i is not None and mode == "corroborated" and values[i, 0] < base[2]["threshold"]:
        return None
    return i


def propose(p, rgb, g, models, *, mode="corroborated", **kw):
    base = models[0]
    for name in ("neighbours", "seams"):
        if kw.get(name) is not None:
            kw[name] = tuple(kw[name])
    result = parent.propose(p, rgb, g, base, **kw)
    near = kw.get("neighbours")
    if (
        not available(result)
        or near is None
        or kw.get("protected")
        or kw.get("incomplete")
        or kw.get("scope", "footprint") != "footprint"
        or kw.get("surface") is None
        or kw.get("origin") is None
    ):
        return result
    z = detector.runs.wall.grid(rgb, g, kw["surface"], kw["origin"], kw.get("spacing", 0.5))
    seams = kw.get("seams") or ()
    parts = detector.detect(p, rgb, g, z, near, seams)
    if not parts:
        return result
    grid, _ = detector.register(p, z, g)
    rows = [
        (
            q,
            parent.filters.measure(p, rgb, grid, g, near, seams, q),
            profiles.features(p, rgb, grid, g, q),
        )
        for q in parts
    ]
    values = score(rows, models)
    v = values[:, 0 if mode == "relaxed" else 2]
    i = decide(rows, values, result, models, mode)
    if i is None:
        return result
    q, f, _ = rows[i]
    if detector.runs.wall.clearance(p, q["part"], g, near, seams) not in ("clear", "remote"):
        return result
    revised = dict(result, footprintReview=draft(q, f, v[i]))
    revised.pop("sectionReview", None)
    return revised

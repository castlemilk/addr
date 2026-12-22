"""Risk-aware candidate selection. Separate confidence in a missing corner from certainty about its bearing."""

import numpy as np
from shapely import Polygon

# Geometry predicts whether both flanking segments support a single corner.
SHAPE = (
    "links",
    "irregular",
    "sharp",
    "axis",
    "right",
    "shortM",
    "longM",
    "balance",
    "newArea",
    "relative",
    "removed",
    "solidity",
    "compact",
    "pathRatio",
    "fitError",
    "spanM",
    "balanceTurn",
    "isSquare",
    "isBlend",
    "isBridge",
)
IMAGE = (
    "match",
    "tree",
    "shadow",
    "support",
    "material",
    "roof",
    "rival",
    "cover",
    "background",
    "localSupport",
    "oldcontrast",
    "newcontrast",
    "oldfall",
    "newfall",
    "oldminEdge",
    "newminEdge",
    "oldadjacent",
    "newadjacent",
)


def inputs(a, vision):
    f = a["f"]
    return [f[k] for k in SHAPE + (IMAGE if vision else ())]


def scores(choices, models):
    if not choices:
        return []
    feature = []
    for vision, m in zip([False, True], models, strict=True):
        y = m.predict([inputs(x, vision) for x in choices])
        feature.append(y[:, 0] * 0.64 + 0.36 * y[:, 1] - 0.65 * y[:, 2])
    return [[float(z) for z in x] for x in zip(*feature, strict=True)]


def evidence(f):
    # A right-angled, intentional step is a stronger prior than an attractive patch of similar colour.
    if f["irregular"] == 0 or (f["sharp"] > 0.98 and f["axis"] > 0.985):
        return "formed setback"
    if f["links"] < 2 or f["shortM"] < 1.35:
        return "too little support"
    if f["removed"] > 0.016:
        return "would cut"
    if f["fitError"] > 0.65:
        return "moves visible end"
    if f["relative"] > 0.19:
        return "too large"
    if f["rival"] > 0.12 or f["cover"] > 0.56:
        return "other surface"
    if f["background"] > 0.34:
        return "open ground"
    if f["support"] < 0.15 and f["roof"] < 0.41 and f["tree"] < 0.36:
        return "unconfirmed"
    return ""


def select(row, values, rules, near=()):
    answers = []
    p = Polygon(*row["start"])
    for i, (choice, (geo, image)) in enumerate(zip(row["opts"], values, strict=True)):
        f = choice["f"]
        q = Polygon(*choice["shape"])
        reason = evidence(f)
        if not reason and any((q - p).distance(other) * row["g"] < 0.20 for other in near):
            reason = "neighbour"
        score = (1 - rules["photo"]) * geo + rules["photo"] * image
        if not reason and score < rules["threshold"]:
            reason = "uncertain"
        # A second, purely geometric baseline uses the longest supported pair of unmodified rays.
        simple = (
            f["shortM"] * (1 - f["right"])
            if choice["kind"] in ("rays", "bridge") and not evidence(f)
            else -np.inf
        )
        answers.append(
            dict(idx=i, score=score, geo=geo, photo=image, reason=reason, baseline=simple)
        )

    def best(pool, name="score"):
        return max(pool, key=lambda v: v[name], default={"idx": None})["idx"]

    picks = dict(
        simple=best([v for v in answers if np.isfinite(v["baseline"])], "baseline"),
        geometry=best(answers, "geo"),
        raw=best(answers),
        after=best([v for v in answers if not v["reason"]]),
    )
    for a in answers:
        a.pop("baseline")
    return picks, answers

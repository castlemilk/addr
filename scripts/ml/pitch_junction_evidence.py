"""Check supplemental spans against independent crease, slope, endpoint and paired-image evidence."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import ImageChops

from . import pitch_junction_spans as spans
from . import roof_line_field as field
from .small_roof_elbows import probabilities

VERSION = "verified-pitch-junctions-v2"
CARD = spans.CARD.with_name(VERSION + ".json")


def independent_view(image, views):
    for view in views:
        if (
            view.size == image.size
            and ImageChops.difference(image.convert("RGB"), view.convert("RGB")).getbbox()
            is not None
        ):
            return view
    return None


def signals(im, roof, g, xy):
    pix, origin, step = field.chip(im, roof, g)
    xy = (xy - origin) / step
    metres = step * g
    old = field.registered()[0]
    ps = []
    for k in range(4):
        r = np.rot90(field.maps(old, np.rot90(pix, k)), -k, axes=(-2, -1)).copy()
        if k % 2:
            r[4:6] *= -1
        for _ in range(k):
            dx = r[6].copy()
            r[6], r[7] = -r[7], dx
        ps.append(r)
    raw = np.mean(ps, axis=0)
    p = 1 / (1 + np.exp(-raw[:4].clip(-30, 30)))
    gradient = np.tanh(raw[6:8])
    delta = xy[:, 1] - xy[:, 0]
    length = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(length[:, None], 1e-8)
    side = np.stack((-u[:, 1], u[:, 0]), axis=1)
    path = xy[:, :1] + delta[:, None] * np.linspace(0.06, 0.94, 19)[None, :, None]
    cols = []
    for plane in p:
        along = field._sample(plane, path)
        flank = np.stack(
            [field._sample(plane, path + s * side[:, None] / metres) for s in (-0.65, 0.65)]
        )
        ends = field._sample(plane, xy)
        cols.extend(
            [
                along.mean(1),
                np.quantile(along, 0.22, axis=1),
                along.max(1),
                flank.max(0).mean(1),
                ends.min(1),
                ends.max(1),
                np.full(len(xy), np.quantile(plane, 0.99)),
            ]
        )
    for distance in (0.45, 1.0):
        slopes = []
        for direction in (-1, 1):
            at = path + side[:, None] * distance * direction / metres
            dx, dy = (field._sample(gr, at) for gr in gradient)
            slopes.append(direction * (dx * side[:, 0, None] + dy * side[:, 1, None]))
        low = np.minimum(*slopes)
        high = np.maximum(*slopes)
        cols.extend([low.mean(1), high.mean(1), (low > 0).mean(1), (high < 0).mean(1)])
    return np.column_stack(cols).astype(np.float32)


def evidence(im, views, roof, g, core, wide, candidates):
    """Use the same columns on development chips, distant roofs and scene crops."""
    old = [
        dict(**{**q, "family": 6}, incumbent=i)
        for i, q in enumerate(wide)
        if q["kind"] in spans.ROLES
    ]
    all_lines = old + candidates
    if not all_lines:
        return [], np.empty((0, 0), np.float32)
    xy = np.array([q["points"] for q in all_lines])
    score = np.array([q["score"] for q in all_lines])
    family = np.array([q["family"] for q in all_lines])
    delta = xy[:, 1] - xy[:, 0]
    length = np.linalg.norm(delta, axis=1)
    cols = [
        score,
        length * g,
        np.full(len(xy), roof.area * g * g),
        *(family == i for i in range(7)),
        np.array([q["kind"] == "valley" for q in all_lines]),
    ]
    a, b, c, d = roof.bounds
    cols.append(length / max(d - b, c - a, 1))
    prior = np.array([p for line in core for p in line["points"]]).reshape(-1, 2)
    basegap = (
        np.linalg.norm(xy[:, :, None] - prior, axis=-1).min(2) * g
        if len(prior)
        else np.full((len(xy), 2), 30.0)
    )
    from shapely import distance, points

    edgegap = distance(points(xy), roof.boundary) * g
    for gaps in (basegap, edgegap, np.minimum(basegap, edgegap)):
        cols.extend([gaps.min(1), gaps.max(1)])
    before = signals(im, roof, g, xy)
    other = independent_view(im, views)
    secondary = before if other is None else signals(other, roof, g, xy)
    x = np.column_stack(
        [*cols, np.full(len(xy), other is not None), before, secondary, np.abs(before - secondary)]
    ).astype(np.float32)
    return all_lines, x


def scored(lines, x, heads):
    if not lines:
        return []
    ps = np.stack([probabilities(x, heads[k]) for k in spans.ROLES])
    output = []
    for i, r in enumerate(lines):
        incumbent = "incumbent" in r
        k = spans.ROLES.index(r["kind"]) if incumbent else ps[:, i].argmax()
        output.append(
            dict(
                **{**r, "kind": spans.ROLES[k], "score": round(float(ps[k, i]), 6)},
                initialScore=r["score"],
            )
        )
    return output


def resolve(core, wide, pool, g, policy):
    indices = {
        q["incumbent"] for q in pool if "incumbent" in q and q["score"] >= policy[q["kind"]]["keep"]
    }
    kept = [q for i, q in enumerate(wide) if i in indices or q["kind"] not in spans.ROLES]
    ranked = sorted((q for q in pool if "incumbent" not in q), key=lambda q: -q["score"])
    added = field.select(
        ranked, {k: policy[k]["add"] for k in spans.ROLES}, g, prior=[*core, *kept]
    )
    return kept, added


def settings():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != card["engine"]
        or hashlib.sha256(spans.CARD.read_bytes()).hexdigest() != card["generator"]
    ):
        raise ValueError("Junction evidence differs from the calibrated version")
    return field.segment_heads(CARD.with_suffix(".npz"), card["selector"]), card


def predict(image, views, roof, g, core, wide, *, audit=None, review=False):
    net, ranker, _ = spans.registered()
    candidates = spans.pool(net, ranker, image, roof, g)
    rows, x = evidence(image, views, roof, g, core, wide, candidates)
    heads, card = settings()
    ranked = scored(rows, x, heads)
    from . import wing_valley_spans as wing

    branches = wing.offers(image, views, roof, g, [*core, *wide])
    if audit is not None:
        audit.extend(q for q in [*ranked, *branches] if "incumbent" not in q)
    return drawing(image, views, roof, g, core, wide, ranked, branches, net, card, review=review)


def complete(core, wide, ranked, branches, g, card, *, review):
    keep, extra = resolve(core, wide, ranked, g, card["policy"])
    accepted = [*core, *keep, *extra]
    returns = field.select(branches, {"valley": card["wingFloor"]}, g, prior=accepted)
    suggestions = (
        shortlist([*ranked, *branches], g, [*accepted, *returns], card["reviewFloor"])
        if review
        else []
    )
    return keep, extra + returns, suggestions


def drawing(image, views, roof, g, core, wide, ranked, branches, session, card, *, review):
    from . import valley_span_replacement as swap

    kept, additional, _ = complete(core, wide, ranked, branches, g, card, review=False)
    prior = core + kept + additional
    candidates = [q for q in ranked if "incumbent" not in q] + branches
    if card["swapThreshold"] <= 1:
        if hashlib.sha256(Path(swap.__file__).read_bytes()).hexdigest() != card["swapEngine"]:
            raise ValueError("Valley replacement differs from its fitted model")
        head = field.segment_heads(CARD.with_suffix(".swap.npz"), card["swapWeights"])["valley"]
        options = swap.alternatives(prior, candidates, g, limit=5)
        x = swap.paired_features(image, views, roof, g, prior, options, session)
        prior = swap.approved(prior, swap.classify(options, x, head), g, card["swapThreshold"])
    suggestions = shortlist(candidates, g, prior, card["reviewFloor"]) if review else []
    return prior, suggestions


def shortlist(ranked, g, prior, floor):
    pool = sorted((q for q in ranked if "incumbent" not in q), key=lambda q: -q["score"])
    return [
        {**q, "reviewOnly": True}
        for q in field.select(pool, {k: floor for k in spans.ROLES}, g, prior=prior)[:2]
    ]

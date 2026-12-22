"""Protect an existing crease and choose a source-supported stop for a short valley."""

import json
from functools import lru_cache

import numpy as np

from . import valley_full_span as parent

VERSION = "full-valley-lines-v35.1"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def evidence(x, weights):
    if not len(x):
        return [], []

    def head(name):
        return {k[len(name) + 1 :]: v for k, v in weights.items() if k.startswith(name + "_")}

    risk = parent.probabilities(x, head("protect"))
    finish = parent.probabilities(x, head("finish"))
    # Ranking rewards a complete stroke and discounts the chance of losing a
    # previous branch. A replacement must preserve its source support to win.
    return risk, (finish * (1 - risk))


def shortlist(options, parent_rules):
    primary = max(
        (q for q in options if q["score"] >= parent_rules[q["family"]]),
        key=lambda q: q["score"],
        default=None,
    )
    straight = [q for q in options if q["family"] in ("extend", "snap")]
    # If the replacement identifies a more distant end, also consider a
    # physically connected continuation of the existing line to that location.
    continuation = None
    if primary is not None and primary["family"] == "replace":
        a = np.asarray(primary["previous"])
        u, length = parent.continuity.unit(a)
        target = np.sort((np.asarray(primary["points"]) - a[0]) @ u)
        same = [q for q in straight if q["old"] == primary["old"] and q["family"] == "extend"]
        if same and max(-target[0], target[1] - length) > 0:

            def difference(q):
                extent = np.sort((np.asarray(q["points"]) - a[0]) @ u)
                return np.linalg.norm(extent - target) / max(length, 1e-4)

            continuation = min(same, key=difference)
            if difference(continuation) > 0.25:
                continuation = None
    return primary, max(straight, key=lambda q: q["finish"], default=None), continuation


def select(choices, rules):
    primary, straight, continuation = choices
    if primary is not None and primary["risk"] <= rules["risk"]:
        return primary
    if continuation is not None and continuation["finish"] >= rules["continuation"]:
        return continuation
    if straight is not None and straight["finish"] >= rules["finish"]:
        return straight
    return None


@lru_cache(maxsize=1)
def load(raw, code, weights, previous):
    cfg = json.loads(raw)
    if (cfg["version"], cfg["code"], cfg["weights"], cfg["previous"]) != (
        VERSION,
        code,
        weights,
        previous,
    ):
        raise ValueError("The protected-line checkpoint changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return cfg, dict(f)


def registered():
    return load(
        CARD.read_bytes(),
        parent.earlier.digest(__file__),
        parent.earlier.digest(WEIGHTS),
        parent.earlier.digest(parent.CARD),
    )


def compute(im, roof, g, base, raw, *, compare=False):
    cfg, weights = registered()
    earlier, original = parent.registered()
    surface = parent.Surface(im, roof, g, base)
    options = surface.offers(raw)
    x = surface.features(options)
    prior = parent.scores(x, original, options, earlier["scoreModes"])
    risk, finish = evidence(x, weights)
    options = [
        {**q, "score": float(p), "risk": float(r), "finish": float(f)}
        for q, p, r, f in zip(options, prior, risk, finish, strict=True)
    ]
    chosen = select(shortlist(options, earlier["rules"]), cfg["rules"])
    graph = parent.draw(
        surface, [chosen] if chosen else [], {**dict.fromkeys(parent.FAMILIES, -2.0), "limit": 1}
    )
    ids = {q["id"] for q in graph["valleySpanChanges"]}
    guarded = {
        **graph,
        "version": VERSION,
        "checkpointSha256": parent.earlier.digest(CARD),
        "lines": [{**q, "source": VERSION} if q["id"] in ids else q for q in graph["lines"]],
    }
    if compare:
        return parent.draw(surface, options, earlier["rules"]), guarded, options
    return guarded


def predict(im, roof, g):
    cfg, eave = parent.field.registered()
    if cfg["releaseCode"] != parent.earlier.digest(parent.policy.base.__file__) or cfg[
        "routeCode"
    ] != parent.earlier.digest(parent.routes.__file__):
        raise ValueError("The source proposal generator changed")
    base = parent.field.parent.predict(im, roof, g)
    raw = parent.policy.base.options(
        im,
        roof,
        g,
        base,
        eave,
        parent.policy.base.load_weights(parent.policy.base.ROUTES, cfg["routeWeights"]),
    )
    return compute(im, roof, g, base, raw)

"""Resolve a nearby pair only when its end geometry or both independent scores support it."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import roof_fold_endpoints as endpoint

prior = endpoint.previous
VERSION = "paired-fold-consensus-v17"
REGISTRATION = endpoint.REGISTRATION.with_name("fold-consensus-v17.json")
GROUPS = (*prior.KINDS, "mixed")
PERMITTED = {
    group: dict(confirm=0.01, add=0.01, margin=0.001, tipVeto=1.01, corroborate=False)
    for group in GROUPS
}
NATIVE = dict(confirm=1.01, add=1.01, margin=0.1, tipVeto=0.55, corroborate=True, spanProof=True)


def evidence(x, prob, rival, common_end, group, existing, endpoint_vote, rule):
    # A nearby second fold can share the same contrast while draining to a different corner.
    if x[-4] >= 0.55 or x[-3] >= rule["terminal"]:
        return None
    if group == "valley":
        eave_a, eave_b = np.expm1(x[20:22])
        if eave_b <= 0.38 and eave_a > eave_b + 0.40:
            return None
    if existing:
        if not endpoint_vote and common_end > 0.75:
            if group == "valley" or (group == "ridge" and x[1] >= 0.30 and x[0] - x[1] < 0.14):
                return None
        if endpoint_vote or (prob >= rule["confirm"] and prob - rival >= rule["margin"]):
            return "both fold models"
        return None
    # For a newly withdrawn line, require the *same end*, a substantial extension,
    # and support for the extended span. Two close parallel wings can be equally real.
    if group == "mixed" or common_end > rule["sharedEndM"] or x[8] < 0.90:
        return None
    long_m, short_m = np.expm1(x[5:7])
    if long_m - short_m < max(0.85, 0.16 * short_m) or x[7] > 0.90:
        return None
    if endpoint_vote or endpoint.policy_choice(x, prob, rival, NATIVE, False):
        return "shared endpoint and photographed extension"
    return None


def decide(layer, pairs, v15, v16, probs, signals, g, policy):
    rows = layer["lines"]
    prev = {(r["kept"], r["withdrawn"]) for r in v15["parallelResolutions"]}
    checked = {(r["kept"], r["withdrawn"]) for r in v16["parallelResolutions"]}
    approved = []
    reasons = {}
    for p, pred, xx in zip(pairs, probs, signals, strict=True):
        i, j = p.indices
        xy, uv = (np.asarray(rows[n]["points"], float) for n in (i, j))
        shared = np.linalg.norm(xy[:, None] - uv, axis=2).min() * g
        group = prior.category(rows, i, j)
        scores = [0.0, 0.0]
        for k, (a, b) in enumerate(((i, j), (j, i))):
            ids = (rows[a]["id"], rows[b]["id"])
            if not p.eligible[k] or ids[::-1] in prev or ids[::-1] in checked:
                continue
            proof = evidence(
                xx[k], pred[k], pred[1 - k], shared, group, ids in prev, ids in checked, policy[group]
            )
            if proof:
                scores[k] = float(pred[k])
                reasons[ids] = proof
        approved.append(scores)
    resolved = endpoint.decide(layer, pairs, v15, approved, signals, PERMITTED)
    resolved["parallelResolutions"] = [
        {**r, "evidence": reasons.get((r["kept"], r["withdrawn"]), r["evidence"])}
        for r in resolved["parallelResolutions"]
    ]
    return resolved


@lru_cache(maxsize=2)
def registered(raw, parent):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["model"] != prior.sha(Path(__file__).read_bytes())
        or card["parent"] != prior.sha(parent)
    ):
        raise ValueError("Consensus policy differs from its validation")
    for group in GROUPS:
        r = card["policy"][group]
        if not (0 < r["confirm"] <= 1.01 and 0 < r["margin"] < 1
                and 0 < r["terminal"] <= 1 and 0 < r["sharedEndM"] <= 1):
            raise ValueError("Invalid paired-fold operating point")
    return card


def releases():
    raw = endpoint.REGISTRATION.read_bytes()
    return (
        prior.registered(prior.REGISTRATION.read_bytes(), prior.parent.REGISTRATION.read_bytes()),
        endpoint.registered(raw, prior.REGISTRATION.read_bytes()),
        registered(REGISTRATION.read_bytes(), raw),
    )


def hypotheses(photo, roof, g, base, release):
    (old, w15), (interim, w16), selected = release
    frame = None
    store = {s: [] for s in ("v15", "v16", "v17")}
    for layer in (base, base["reviewCrests"]):
        possible = list(prior.bands(layer, g)) if roof.geom_type == "Polygon" and roof.is_valid else []
        if possible and frame is None:
            frame = endpoint.Aerial(photo, roof, g)
        pairs = [p for i, j, band in possible if (p := prior.evidence(frame, layer, i, j, band))]
        xx = [endpoint.features(frame, layer, pair) for pair in pairs]
        probs = endpoint.infer(xx, w16)
        v15 = prior.resolve(layer, pairs, prior.rate(pairs, w15), old["policy"])
        v16 = endpoint.decide(layer, pairs, v15, probs, xx, interim["policy"])
        v17 = decide(layer, pairs, v15, v16, probs, xx, g, selected["policy"])
        for key, v in zip(store, (v15, v16, v17), strict=True):
            store[key].append(v)
    out = {"v14": base}
    for key, version, registry in (("v15", prior.VERSION, prior.REGISTRATION),
                                   ("v16", endpoint.VERSION, endpoint.REGISTRATION),
                                   ("v17", VERSION, REGISTRATION)):
        auto, review = store[key]
        out[key] = {**auto, "reviewCrests": review, "version": version,
                    "checkpointSha256": prior.sha(registry.read_bytes())}
    return out


def predict(photo, roof, g):
    return hypotheses(photo, roof, g, prior.parent.predict(photo, roof, g), releases())["v17"]

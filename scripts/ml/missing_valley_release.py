"""Combine an independent branch detector with measured roof and photograph evidence."""

import json
from functools import lru_cache

import numpy as np

from . import missing_valley_evidence as evidence
from . import missing_valley_policy as policy
from . import missing_valleys as raw
from . import valley_return_detector as returns

edge = raw.edge
VERSION = "missing-valley-branches-v37"
CARD = raw.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
previous = raw.previous
field = raw.field
NETWORK = raw.NETWORK


def evidence_scores(x, weights):
    if not len(x):
        return np.empty(0)

    def head(prefix):
        return edge.probabilities(
            x, {k[len(prefix) + 1 :]: v for k, v in weights.items() if k.startswith(prefix + "_")}
        )

    return head("valley") * (0.72 + 0.28 * head("span"))


def mix(detection, proof, power):
    if power == 0:
        return np.where(np.isfinite(detection), detection, 0)
    if power == 1:
        return proof
    first = np.where(np.isfinite(detection), detection, proof * 0.65)
    return first.clip(0, 1) ** (1 - power) * proof.clip(0, 1) ** power


def augmented(photo, roof, g, base, options, earlier):
    opts = [*options, *evidence.extra(roof, g, base, options, earlier)]
    return opts, evidence.features(photo, roof, g, base, [q["points"] for q in opts])


@lru_cache(maxsize=1)
def load(content, digests):
    cfg = json.loads(content)
    keys = (
        "code",
        "evidenceCode",
        "detectorCard",
        "weights",
        "policyCode",
        "returnCode",
        "returns",
    )
    if cfg["version"] != VERSION or tuple(cfg[key] for key in keys) != digests:
        raise ValueError("Frozen valley verifier changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return cfg, dict(f)


def registered():
    raw.registered()
    paths = (
        __file__,
        evidence.__file__,
        raw.CARD,
        WEIGHTS,
        policy.__file__,
        returns.__file__,
        returns.WEIGHTS,
    )
    return load(CARD.read_bytes(), tuple(edge.digest(p) for p in paths))


def apply(graph, roof, g, options, scores, selected):
    layer = raw.apply(graph, roof, g, options, scores, selected)
    ids = {q["id"] for q in layer["missingValleyChanges"]}
    return {
        **layer,
        "version": VERSION,
        "checkpointSha256": edge.digest(CARD),
        "lines": [{**q, "source": VERSION} if q["id"] in ids else q for q in layer["lines"]],
    }


def compute(photo, roof, g, graph, earlier, *, compare=False, setting="automatic"):
    cfg, weights = registered()
    _, detector = raw.registered()
    options, x = raw.features(photo, roof, g, graph, earlier)
    opts, z = augmented(photo, roof, g, graph, options, earlier)
    old = np.r_[raw.confidence(x, detector), np.full(len(opts) - len(options), np.nan)]
    extra = returns.propose(photo, roof, g, graph)
    detector = np.r_[old, np.full(len(extra), np.nan)]
    proof = np.r_[evidence_scores(z, weights), np.zeros(len(extra))]
    eaves = np.r_[np.zeros(len(opts)), np.asarray([q["returnScore"] for q in extra], dtype=float)]
    opts.extend(extra)
    scores = policy.score(
        opts, detector, proof, eaves, policy.corroboration(opts, g), cfg["rules"][setting]
    )
    selected = raw.select(opts, scores, g, cfg["threshold"], cfg["limit"])
    result = apply(graph, roof, g, opts, scores, selected)
    if compare:
        return result, [
            {**q, "score": round(float(s), 7)} for q, s in zip(opts, scores, strict=True)
        ]
    return result


def predict(photo, roof, g, *, setting="automatic"):
    base, old = previous.compute(
        photo, roof, g, edge.baseline.predict(photo, roof, g), compare=True
    )
    return compute(photo, roof, g, base, [q["points"] for q in old], setting=setting)

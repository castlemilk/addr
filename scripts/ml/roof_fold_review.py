"""Keep a parallel alternative visible when one verifier finds an independent fold plausible."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import roof_fold_consensus as consensus

prior = consensus.prior
endpoint = consensus.endpoint
VERSION = "guarded-fold-review-v17.1"
REGISTRATION = consensus.REGISTRATION.with_name("fold-review-v17-1.json")


def photographed_extension(x, p, rival):
    if endpoint.policy_choice(x, p, rival, consensus.NATIVE, False):
        return True
    start = len(prior.FEATURES)
    along = x[start : start + len(endpoint.LINE_FEATURES)]
    other = x[start + len(endpoint.LINE_FEATURES) : start + 2 * len(endpoint.LINE_FEATURES)]
    # In addition to a shared end, require a centred transition across multiple quarters
    # and a second photographed termination on the proposed longer fold.
    return bool(
        p >= 0.80
        and p - rival >= 0.30
        and along[0] >= 0.50
        and along[0] - other[0] >= 0.15
        and along[2] >= 1.15
        and along[4] >= 0.035
        and along[8] >= 0.30
        and along[8] >= other[8] + 0.08
    )


def safeguard(layer, v15, v16, v17, measurements):
    original = {(d["kept"], d["withdrawn"]) for d in v15["parallelResolutions"]}
    verified = {(d["kept"], d["withdrawn"]) for d in v16["parallelResolutions"]}
    accepted = []
    reopened = []
    for d in v17["parallelResolutions"]:
        pair = (d["kept"], d["withdrawn"])
        if pair in original:
            justified = pair in verified
        else:
            evidence = measurements(*pair)
            justified = evidence is not None and photographed_extension(*evidence)
        if justified:
            accepted.append(d)
        else:
            reopened.append(d)
    if not reopened:
        return {**v17, "disputedPairs": []}
    removed = {d["withdrawn"] for d in accepted}
    lines = [r for r in layer["lines"] if r["id"] not in removed]
    checks = {}
    for old in (v15, v16, v17):
        for check in old.get("parallelChecks", []):
            pair = frozenset(check["lines"])
            if not removed.intersection(pair):
                checks[pair] = check
    disputes = []
    for d in reopened:
        ids = [d["kept"], d["withdrawn"]]
        if removed.intersection(ids):
            continue
        check = dict(
            lines=ids, kinds=[d["keptKind"], d["withdrawnKind"]], point=d["point"], gapM=d["gapM"]
        )
        checks[frozenset(ids)] = check
        disputes.append(check)
    return {
        **v17,
        "lines": lines,
        "parallelChecks": list(checks.values()),
        "parallelResolutions": accepted,
        "disputedPairs": disputes,
    }


@lru_cache(maxsize=2)
def registered(raw, parent):
    c = json.loads(raw)
    if (
        c["version"] != VERSION
        or c["model"] != prior.sha(Path(__file__).read_bytes())
        or c["parent"] != prior.sha(parent)
    ):
        raise ValueError("Reviewed fold policy differs from its frozen release")
    return c


def protect(photo, roof, g, versions, weights):
    frame = None
    output = []
    for tier in ("automatic", "review"):

        def drawing(stage, tier=tier):
            v = versions[stage]
            return v if tier == "automatic" else v["reviewCrests"]

        base = drawing("v14")
        indices = {r["id"]: i for i, r in enumerate(base["lines"])}

        def measure(win, drop, indices=indices, base=base):
            nonlocal frame
            if frame is None:
                frame = endpoint.Aerial(photo, roof, g)
            i, j = indices[win], indices[drop]
            # Match the original input order before extracting directional features.
            a, b = sorted((i, j))
            pts = [np.asarray(base["lines"][k]["points"]) for k in (a, b)]
            band = prior.continuity.overlap(*pts, g)
            pair = None if band is None else prior.evidence(frame, base, a, b, band)
            if pair is None:
                return None
            signals = endpoint.features(frame, base, pair)
            scores = endpoint.infer([signals], weights)[0]
            k = int(i != a)
            return signals[k], scores[k], scores[1 - k]

        output.append(safeguard(base, drawing("v15"), drawing("v16"), drawing("v17"), measure))
    return {
        **output[0],
        "reviewCrests": output[1],
        "version": VERSION,
        "checkpointSha256": prior.sha(REGISTRATION.read_bytes()),
    }


def predict(photo, roof, g):
    registered(REGISTRATION.read_bytes(), consensus.REGISTRATION.read_bytes())
    release = consensus.releases()
    base = prior.parent.predict(photo, roof, g)
    return protect(
        photo, roof, g, consensus.hypotheses(photo, roof, g, base, release), release[1][1]
    )

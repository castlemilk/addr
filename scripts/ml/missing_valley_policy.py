"""Use independent geometric witnesses and calibrate scores for each way of starting a branch."""

import numpy as np

from . import missing_valleys as raw

NAMES = ("return", "earlier", "image")


def family(name):
    if name == "eave return":
        return "return"
    if name in ("earlier", "stop at fold"):
        return "earlier"
    return "image"


def corroboration(opts, g):
    p = np.asarray([q["points"] for q in opts]).reshape(-1, 2, 2)
    if not len(p):
        return np.zeros(0, int)
    d = p[:, 1] - p[:, 0]
    le = np.linalg.norm(d, axis=1).clip(0.001)
    u = d / le[:, None]
    cosine = abs(u @ u.T)
    center = p.mean(1)
    delta = center[None] - center[:, None]
    along = abs(np.einsum("ijk,ik->ij", delta, u))
    overlap = np.minimum(
        np.minimum(le[:, None], le[None]), ((le[:, None] + le[None] * cosine) / 2 - along).clip(0)
    )
    side = abs(raw.edge.cross(delta, u[:, None])) * g
    agree = (
        (cosine > np.cos(np.deg2rad(10)))
        & (side < 0.34)
        & (overlap > 0.68 * np.minimum(le[:, None], le[None]))
        & (np.minimum(le[:, None], le[None]) > 0.64 * np.maximum(le[:, None], le[None]))
    )
    types = np.array(
        [
            {"centre": "net", "seam": "net", "stop at fold": "earlier"}.get(
                q["source"], q["source"]
            )
            for q in opts
        ]
    )
    return np.sum([agree[:, types == k].any(1) for k in np.unique(types)], axis=0)


def parts(opts):
    return np.asarray([family(q["source"]) for q in opts])


def normalized(scores, threshold):
    return scores / (scores + threshold)


def score(opts, detector, proof, returns, votes, rules):
    from .missing_valley_release import mix

    groups = parts(opts)
    out = np.zeros(len(opts))
    for key, rule in rules.items():
        if rule is None:
            continue
        choose = (groups == key) & (votes >= rule["witnesses"])
        if key == "return":
            s = returns[choose]
        else:
            s = mix(detector[choose], proof[choose], rule["power"])
        out[choose] = normalized(s, rule["threshold"])
    return out

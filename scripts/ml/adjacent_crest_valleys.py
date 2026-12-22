"""Infer the shared drain between two parallel, full-width roof crests."""

from itertools import combinations

import numpy as np


def query_pair(a, b):
    if np.linalg.norm(a[0] - b[1]) + np.linalg.norm(a[1] - b[0]) < np.linalg.norm(
        a[0] - b[0]
    ) + np.linalg.norm(a[1] - b[1]):
        b = b[::-1]
    # Canonical side order makes the learned fractional position reproducible.
    if tuple(a.mean(0)) > tuple(b.mean(0)):
        a, b = b, a
    av = a[1] - a[0]
    bv = b[1] - b[0]
    length_a = np.linalg.norm(av)
    length_b = np.linalg.norm(bv)
    if min(length_a, length_b) < 5 or min(length_a, length_b) < 0.86 * max(length_a, length_b):
        return None
    u = av / length_a
    if abs(u @ (bv / length_b)) < 0.996:
        return None
    width = abs((b.mean(0) - a.mean(0)) @ (u[::-1] * [-1, 1]))
    if not 2.2 <= width <= 22 or abs((b.mean(0) - a.mean(0)) @ u) > 1.5:
        return None
    return a, b, float(width)


def offset(path, nominal):
    if np.linalg.norm(nominal[0] - path[1]) < np.linalg.norm(nominal[0] - path[0]):
        path = path[::-1]
    return np.linalg.norm(path - nominal, axis=1).max()


def choose(a, b, native, fraction, deviation):
    nominal = a * (1 - fraction) + b * fraction
    width = np.linalg.norm(b.mean(0) - a.mean(0))
    candidates = [(offset(p, nominal), p) for p in native]
    if not candidates:
        return None
    gap, p = min(candidates, key=lambda t: t[0])
    if gap > min(0.85, width * deviation):
        return None
    return p


def propose(parent, drawn, roof, g, bank, crest_head, policy):
    from .first_valley_junctions import insert, scores

    if not len(bank["bay"]):
        return []
    active = drawn["firstValleyJunction"]["added"]
    if any(q["kind"] == "eave to junction" for q in active):
        return []
    mask = bank["through"].astype(bool)
    native = bank["p"][mask]
    if len(native) < 3:
        return []
    prob = scores(bank["x"][mask], crest_head)

    def crest(edge):
        near = [i for i, p in enumerate(native) if offset(p, edge) < 0.48]
        return max((prob[i] for i in near), default=0.0)

    if len(active) >= 2:
        anchors = [np.asarray(q["points"]) * g for q in active]
    else:
        anchors = []
        for i in np.argsort(-prob, kind="stable"):
            if prob[i] < 0.1 or len(anchors) >= 14:
                break
            if not any(offset(native[i], old) < 0.85 for old in anchors):
                anchors.append(native[i])
    values = []
    for a, b in combinations(anchors, 2):
        pair = query_pair(a, b)
        if pair is None:
            continue
        a, b, width = pair
        center = (a + b) / 2
        first, second = crest(a), crest(b)
        if min(first, second) < 0.10:
            continue
        if any(
            offset(p, center) < width * 0.36 and crest(p) > min(first, second)
            for p in anchors
            if offset(p, a) > 0.55 and offset(p, b) > 0.55
        ):
            continue
        middle = choose(a, b, native, policy["fraction"], policy["toleranceFraction"])
        if middle is None:
            continue
        margin = min(first, second) - crest(middle)
        if margin <= 0:
            continue
        graph = insert(parent, middle / g, roof, g, float(margin))
        if graph is None:
            continue
        values.append((float(margin), float(min(first, second)), graph))
    return sorted(values, key=lambda v: (-v[0], -v[1]))


def apply(parent, drawn, roof, g, bank, crest_head, card):
    options = propose(parent, drawn, roof, g, bank, crest_head, card)
    for margin, strength, updated in options:
        if margin < card["margin"] or strength < card["minimumCrest"]:
            continue
        line = updated["lines"][-1]
        decision = drawn["firstValleyJunction"]
        decision = {k: v for k, v in decision.items() if k != "nomination"}
        return {
            **updated,
            "firstValleyJunction": {
                **decision,
                "added": [
                    dict(
                        id=line["id"],
                        kind="drain between paired crests",
                        points=line["points"],
                        score=round(margin, 5),
                    )
                ],
                "crestPair": {
                    "replacedCandidates": len(decision["added"]),
                    "margin": round(margin, 5),
                },
            },
        }
    # Two unconfirmed full-width drains in a bank can also be the adjoining crests.
    # The trial draws the intervening native seam only when both proposed runs end at eaves.
    decision = drawn["firstValleyJunction"]
    added = decision["added"]
    if (
        len(added) == 2
        and len(bank["bay"])
        and all(
            q["kind"] in ("parallel roof bay", "across eaves", "between photographed crests")
            for q in added
        )
    ):
        candidates = [np.asarray(q["points"]) * g for q in added]
        candidate_pair = query_pair(*candidates)
        if candidate_pair is not None:
            a, b, _ = candidate_pair
            middle = choose(
                a,
                b,
                bank["p"][bank["through"].astype(bool)],
                card["fraction"],
                card["toleranceFraction"],
            )
            if middle is not None:
                from .first_valley_junctions import insert

                nominal = a * (1 - card["fraction"]) + b * card["fraction"]
                residual = offset(middle, nominal)
                tolerance = min(
                    0.85, np.linalg.norm(b.mean(0) - a.mean(0)) * card["toleranceFraction"]
                )
                agreement = float(np.clip(1 - residual / max(tolerance, 1e-6), 0, 1))
                revised = insert(parent, middle / g, roof, g, agreement)
                if revised is not None:
                    q = revised["lines"][-1]
                    addition = dict(
                        id=q["id"],
                        points=q["points"],
                        score=round(agreement, 5),
                        kind="drain between paired crests",
                    )
                    return {
                        **revised,
                        "firstValleyJunction": {
                            **decision,
                            "added": [addition],
                            "review": decision["review"],
                            "crestPair": {
                                "replacedCandidates": 2,
                                "fraction": card["fraction"],
                                "edgeFitM": round(residual, 4),
                                "basis": "intervening photographed seam",
                                "alternateCrests": [q["points"] for q in added],
                            },
                        },
                    }
    return drawn

"""Identify aerial valley returns using roof junctions, photographed seams and a fitted classifier."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.special import expit

from . import aerial_valley_evidence as ev
from . import roof_valley_network as seams
from . import roof_valley_outlets as parent
from . import roof_valley_weights as guard

VERSION = "aerial-valleys-v29"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
WEIGHTS = parent.REGISTRATION.with_name("aerial-valley-weights-v29.json")
digest = parent.parent.digest
FEATURE = {name: i for i, name in enumerate(ev.NAMES)}


def arrays(weights):
    return [
        (
            np.asarray(n["feature"]),
            np.asarray(n["at"]),
            np.asarray(n["left"]),
            np.asarray(n["right"]),
            np.asarray(n["value"]),
            np.array(n["leaf"], bool),
        )
        for n in weights["trees"]
    ]


def predict_scores(x, weights, forest=None):
    x = np.asarray(x, dtype=np.float32)
    if not len(x):
        return np.empty(0, float)
    if x.ndim != 2 or x.shape[1] != len(ev.NAMES) or not np.isfinite(x).all():
        raise ValueError("Invalid aerial evidence vector")
    total = np.full(len(x), weights["bias"], float)
    ids = np.arange(len(x))
    for feature, threshold, left, right, value, leaf in (
        arrays(weights) if forest is None else forest
    ):
        at = np.zeros(len(x), int)
        running = ~leaf[at]
        while running.any():
            i = ids[running]
            node = at[i]
            at[i] = np.where(x[i, feature[node]] <= threshold[node], left[node], right[node])
            running = ~leaf[at]
        total += value[at]
    return expit(total)


def same(p, q, width=0.70, share=0.45, angle=0.956):
    u, length = ev.unit(p)
    v, s = ev.unit(q)
    if abs(u @ v) < angle:
        return False
    t = np.sort((q - p[0]) @ u)
    overlap = min(length, t[1]) - max(0.0, t[0])
    if overlap < share * min(length, s):
        return False
    mid = p[0] + u * (max(0.0, t[0]) + min(length, t[1])) / 2
    offset = abs((mid - q[0]) @ ev.normal(v))
    return offset <= width


def locked(row, protected):
    return (
        row.get("checked")
        or row.get("humanEdited")
        or row.get("source") not in guard.VALLEY_SOURCES
        or row.get("typeSource")
        or row["id"] in protected
    )


def attached(row, lines, g, apexes):
    p = np.array(row["points"])
    if any(np.linalg.norm(p - node["point"], axis=1).min() * g <= 0.24 for node in apexes):
        return True
    return any(
        np.linalg.norm(p[:, None] - other["points"], axis=2).min() * g < 0.24
        for other in lines
        if other["id"] != row["id"]
    )


def quality(x, name):
    return x[..., FEATURE[name]]


def coupled_options(proposals, x, probabilities, layer, g):
    """Rank pairs with one exact inland junction and independent evidence on both arms."""
    from collections import defaultdict

    heads = defaultdict(list)
    for i, r in enumerate(proposals):
        if r.kind not in ("inward_corner", "opposite_arm"):
            continue
        head = r.points[1 if r.kind == "inward_corner" else 0]
        heads[tuple(head.round(5))].append(i)
    old = [np.asarray(v["points"]) * g for v in layer["lines"] if v["kind"] == "valley"]
    pairs = []
    for members in heads.values():
        for k, i in enumerate(members):
            a = proposals[i]
            for j in members[k + 1 :]:
                b = proposals[j]
                if a.group == b.group:
                    continue
                if a.kind == b.kind:
                    if (
                        a.kind != "inward_corner"
                        or min(x[[i, j], FEATURE["valley_junction"]]) < 0.99
                    ):
                        continue
                    # A native crease on either side of a projecting wing locates its common head.
                    if min(probabilities[[i, j]]) < 0.4 or max(x[[i, j], FEATURE["other_arm"]]) < 8:
                        continue
                    side = max((i, j), key=lambda k: quality(x[k], "native_coverage"))
                    if (
                        quality(x[side], "native_coverage") < 0.48
                        or quality(x[side], "line_support") < 0.60
                    ):
                        continue
                    strength = (
                        min(probabilities[[i, j]])
                        + 0.50 * quality(x[side], "native_coverage")
                        + 0.40 * quality(x[side], "line_support")
                        + 0.015 * np.clip(quality(x[side], "consistent_step"), -5, 8)
                    )
                else:
                    c, o = (i, j) if a.kind == "inward_corner" else (j, i)
                    ratio = quality(x[o], "length") / quality(x[c], "length")
                    if (
                        not 0.78 <= ratio <= 1.28
                        or probabilities[c] < 0.75
                        or probabilities[o] < 0.10
                        or quality(x[o], "native_coverage") < 0.50
                        or quality(x[o], "line_support") < 0.60
                        or quality(x[c], "line_support") < 0.48
                        or quality(x[o], "other_arm") < 5.5
                        or not any(same(proposals[c].points, q) for q in old)
                    ):
                        continue
                    strength = (
                        probabilities[c]
                        + 0.35 * quality(x[o], "native_coverage")
                        + 0.30 * quality(x[o], "line_support")
                        - abs(np.log(ratio))
                    )
                pairs.append((strength, (i, j)))
    return [indices for _, indices in sorted(pairs, key=lambda t: (-t[0], t[1]))]


def score_options(proposals, x, probabilities, policy):
    options = []
    strong = {
        r.group
        for r, v in zip(proposals, x, strict=True)
        if r.kind == "recurring_arm"
        and quality(v, "native_coverage") >= 0.85
        and quality(v, "consistent_step") >= 2
        and quality(v, "line_support") >= 0.45
    }
    for i, (r, v, prob) in enumerate(zip(proposals, x, probabilities, strict=True)):
        if r.kind == "existing":
            continue
        if r.kind == "recurring_arm":
            native = quality(v, "native_coverage")
            if len(strong) < 2 or native < 0.68:
                continue
            if r.group not in strong and (native < 0.9 or quality(v, "consistent_step") < 2.5):
                continue
            merit = 1.4 + 0.04 * min(8, quality(v, "length")) + 0.09 * native + 0.08 * prob
        else:
            cutoff = policy["corner"] if r.kind == "inward_corner" else policy["opposite"]
            if (
                prob < cutoff
                or quality(v, "native_coverage") < 0.55
                or quality(v, "line_support") < 0.45
            ):
                continue
            if r.kind == "opposite_arm" and quality(v, "other_arm") < 4.5:
                continue
            merit = prob + 0.004 * min(10, quality(v, "length"))
        options.append((float(merit), i))
    return [i for _, i in sorted(options, key=lambda z: (-z[0], z[1]))]


def choose(layer, proposals, x, prob, g, policy, *, ranked=None):
    rows = list(layer["lines"])
    apexes = layer.get("apexes", ())
    protected = guard.pending(layer)
    original = {r.group: [] for r in proposals if r.kind == "existing"}
    for i, r in enumerate(proposals):
        if r.kind == "existing":
            original[r.group].append(i)
    used = set()
    modified = set()
    edits = []
    if ranked is None:
        ranked = score_options(proposals, x, prob, policy)

    def previous_score(row):
        for i in original.get(row["id"], ()):
            if np.allclose(proposals[i].points, np.asarray(row["points"]) * g, atol=0.0002):
                return float(prob[i])
        return None

    def place(i, coupled=False):
        r = proposals[i]
        p = r.points
        if r.group in used or len(used) >= policy["limit"]:
            return False
        nearby = [v for v in rows if v["kind"] == "valley" and same(p, np.array(v["points"]) * g)]
        if len(nearby) > 1:
            return False
        prior = nearby[0] if nearby else None
        if prior:
            if (
                prior["id"] in modified
                or locked(prior, protected)
                or attached(prior, rows, g, apexes)
            ):
                return False
            old = np.asarray(prior["points"]) * g
            prior_p = previous_score(prior)
            if prior_p is None:
                return False
            if ev.unit(old)[0] @ ev.unit(p)[0] < 0:
                p = p[::-1].copy()
            if np.max(np.linalg.norm(old - p, axis=1)) < (0.16 if coupled else 0.33):
                return False
            if r.kind == "recurring_arm":
                if (
                    prior.get("source") != "pairedRidgeReturns"
                    or ev.unit(p)[1] < ev.unit(old)[1] + 0.38
                ):
                    return False
            elif prob[i] < prior_p + policy["replaceMargin"]:
                return False
        others = [v for v in rows if v is not prior]
        pixel = p / g
        if seams.conflict(pixel, [np.asarray(v["points"]) for v in others], g):
            return False
        if prior:
            row = {
                **prior,
                "points": pixel.round(4).tolist(),
                "positionSource": "aerialValleyReturn",
            }
            rows[rows.index(prior)] = row
            modified.add(prior["id"])
        else:
            key = hashlib.sha256(
                np.asarray(sorted(pixel.round(4).tolist()), dtype="<f8").tobytes()
            ).hexdigest()[:12]
            row = dict(
                id="aerial-valley-" + key,
                kind="valley",
                source="aerialValleyReturn",
                points=pixel.round(4).tolist(),
                score=round(float(prob[i]), 6),
            )
            rows.append(row)
        used.add(r.group)
        edits.append(
            dict(
                method="place" if prior else "add",
                id=row["id"],
                before=prior,
                guide="shared_junction" if coupled else r.kind,
                probability=round(float(prob[i]), 6),
            )
        )
        return True

    for left, right in coupled_options(proposals, x, prob, layer, g):
        if (
            used.intersection((proposals[left].group, proposals[right].group))
            or len(used) + 2 > policy["limit"]
        ):
            continue
        # Commit both branches or neither. A protected seam can veto the whole junction.
        prior_rows, prior_used, prior_modified, n = (
            rows.copy(),
            used.copy(),
            modified.copy(),
            len(edits),
        )
        if not (place(left, True) and place(right, True)):
            rows, used, modified = prior_rows, prior_used, prior_modified
            del edits[n:]
    for i in ranked:
        place(i)
    if policy["withdraw"] > 0:
        for row in list(rows):
            if (
                row["kind"] != "valley"
                or row["id"] in modified
                or locked(row, protected)
                or attached(row, rows, g, apexes)
            ):
                continue
            old = previous_score(row)
            if old is None or old >= policy["withdraw"]:
                continue
            ids = original[row["id"]]
            # Require an isolated original detection with weak support both along
            # its native seam and in the neural line field.
            if any(
                quality(x[j], "native_coverage") > 0.56 or quality(x[j], "line_support") > 0.55
                for j in ids
            ):
                continue
            rows.remove(row)
            edits.append(
                dict(
                    method="withdraw",
                    id=row["id"],
                    before=row,
                    guide="weak_isolated_line",
                    probability=round(old, 6),
                )
            )
    return {**layer, "lines": rows, "aerialValleyEdits": edits}


@lru_cache(maxsize=1)
def release(card_bytes, weight_bytes, code, parent_sha, extractor):
    card = json.loads(card_bytes)
    if (
        card["code"] != code
        or card["parent"] != parent_sha
        or card["extractor"] != extractor
        or hashlib.sha256(weight_bytes).hexdigest() != card["weights"]
    ):
        raise ValueError("Aerial valley model differs from its registration")
    w = json.loads(weight_bytes)
    if w["features"] != list(ev.NAMES) or w["extractor"] != extractor:
        raise ValueError("Aerial valley feature order changed")
    return card, w, arrays(w)


def apply(photo, roof, g, base):
    if base.get("version") != parent.VERSION or base.get("checkpointSha256") != digest(
        parent.REGISTRATION
    ):
        raise ValueError("Aerial valley returns require the frozen v28.1 drawing")
    card, w, forest = release(
        REGISTRATION.read_bytes(),
        WEIGHTS.read_bytes(),
        digest(__file__),
        base["checkpointSha256"],
        digest(ev.__file__),
    )
    layers = {"automatic": base, "review": base["reviewCrests"]}
    props, x = ev.pool(photo, roof, g, layers)
    probs = predict_scores(x, w, forest)
    out = {
        tier: choose(layer, props, x, probs, g, card["policy"][tier])
        for tier, layer in layers.items()
    }
    return {
        **out["automatic"],
        "reviewCrests": out["review"],
        "version": VERSION,
        "checkpointSha256": digest(REGISTRATION),
    }


def predict(photo, roof, g):
    from .query_scene_folds import place_valleys

    return apply(photo, roof, g, place_valleys(photo, roof, g))

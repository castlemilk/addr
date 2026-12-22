"""Draw photo-supported valleys and peaks in the automatic roof graph."""

import hashlib
import io
import json
from functools import lru_cache

import numpy as np

from . import roof_seam_guard as parent
from . import roof_structure_evidence as ev
from .valley_branches import probabilities

VERSION = "automatic-roof-v31"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
WEIGHTS = {
    k: REGISTRATION.with_name(VERSION + "-" + k + ".npz") for k in ("valley", "apex", "placement")
}
digest = parent.digest


def protected(row):
    return bool(
        row.get("checked")
        or row.get("humanEdited")
        or row.get("source") in ("human", "manual")
        or row.get("typeSource")
    )


def compatible(old, new, others, g):
    for row in others:
        if parent.collides(new, row, g) and (old is None or not parent.collides(old, row, g)):
            return False
    return True


def safe_ends(q, original, others, peaks, g):
    pts = parent.parent.contacts(original, others, peaks, g)
    return parent.parent.fit_contacts(q, pts, g)


def review_options(layers):
    auto, review = layers["automatic"], layers["review"]
    original = {r["id"]: r for r in auto["lines"]}
    final = {r["id"]: r for r in review["lines"]}
    options = []
    for e in review.get("seamValleyEdits", ()):
        uid = e["id"]
        if e["method"] == "withdraw" or uid not in final:
            continue
        old = original.get(uid)
        if old and (
            old["points"] == final[uid]["points"]
            or parent.parent.protected(old, parent.parent.geometry.guard.pending(auto))
        ):
            continue
        if old is None and e["method"] == "replace":
            continue
        options.append((e, old, final[uid]))
    return options


def correct_valleys(layers, groups, prob, g, policy):
    auto = layers["automatic"]
    rows = {r["id"]: r for r in auto["lines"]}
    edits = []
    # Both photographic tiers already use the independently trained v30 pair verifier.
    # Bring qualified additions and corrections into the actual automatic drawing.
    added = False
    for edit, old, new in sorted(review_options(layers), key=lambda opt: -opt[0]["score"]):
        if old is None and added:
            continue
        threshold = policy["acceptAdd" if old is None else "acceptMove"]
        if edit["score"] < threshold:
            continue
        others = [r for r in rows.values() if r["id"] != new["id"]]
        q = np.asarray(new["points"])
        if old is not None:
            q = safe_ends(q, old, others, auto.get("apexes", ()), g)
            if q is None:
                continue
        revised = {**new, "points": q.round(4).tolist(), "positionSource": "automaticPhotoSeam"}
        if compatible(old, revised, others, g):
            if old is None:
                added = True
            rows[new["id"]] = revised
            edits.append(
                dict(
                    id=new["id"],
                    method="promote" if old is None else "realign",
                    guide=edit["guide"],
                )
            )
    reserved = {e["id"] for e in edits}
    for group, score in zip(groups, prob, strict=True):
        row = group.parent
        uid = row["id"]
        if uid in reserved or len(score) < 2:
            continue
        others = [r for r in rows.values() if r["id"] != uid]
        if row.get("source") == "candidateValleyBridge":
            ends = [rows[line]["points"][j] for line, j in row["tips"] if line in rows]
            if len(ends) != 2:
                continue
            # Only a connected path can be emitted. An alternative that misses its
            # incident tips remains a geometric hypothesis.
            shift = np.linalg.norm(group.points - ends, axis=2).max(1) * g
            if not np.any((shift <= 0.30) & (score >= policy["bridge"])):
                continue
            new = dict(
                id=uid,
                kind="valley",
                source="automaticPhotoBridge",
                points=ends,
                score=round(float(score[shift <= 0.30].max()), 6),
            )
            if compatible(None, new, others, g):
                rows[uid] = new
                edits.append(dict(id=uid, method="bridge"))
            continue

        kinds = np.asarray(group.kinds)
        # Only replace one branch with two when both arms agree at a photographed turn.
        # The two lines share one vertex; a collinear subdivision cannot qualify.
        first = np.flatnonzero(kinds == "first_half")
        last = np.flatnonzero(kinds == "last_half")
        split = False
        if len(first) and len(last):
            a, b = np.meshgrid(first, last, indexing="ij")
            a, b = a.ravel(), b.ravel()
            u = ev.vectors(group.points)[0]
            hit = (np.linalg.norm(group.points[a, 1] - group.points[b, 0], axis=1) * g < 0.04) & (
                (u[a] * u[b]).sum(1) < np.cos(np.deg2rad(12))
            )
            val = np.minimum(score[a], score[b])
            hit &= (val >= policy["split"]) & (val >= score[0] + policy["margin"])
            for ix in np.flatnonzero(hit)[np.argsort(-val[hit], kind="stable")][:5]:
                one, two = (
                    {
                        **row,
                        "points": group.points[j].round(4).tolist(),
                        "positionSource": "automaticPhotoAlignment",
                    }
                    for j in (a[ix], b[ix])
                )
                qa, qb = np.asarray(one["points"]), np.asarray(two["points"])
                ends = safe_ends(np.stack((qa[0], qb[1])), row, others, auto.get("apexes", ()), g)
                if ends is None:
                    continue
                one["points"][0], two["points"][1] = ends.round(4).tolist()
                two["id"] = uid + "-return"
                if (
                    two["id"] in rows
                    or not compatible(row, one, others, g)
                    or not compatible(None, two, [*others, one], g)
                ):
                    continue
                rows[uid] = one
                rows[two["id"]] = two
                edits.append(dict(id=uid, additionalId=two["id"], method="split"))
                split = True
                break
        if split:
            continue
        valid = np.flatnonzero(
            np.isin(kinds, ["aligned", "corner_link", "pivot"])
            & (score >= policy["move"])
            & (score >= score[0] + policy["margin"])
        )
        for i in valid[np.argsort(-score[valid], kind="stable")][:8]:
            q = group.points[i]
            if np.linalg.norm(q[1] - q[0]) < 0.73 * np.linalg.norm(
                group.points[0, 1] - group.points[0, 0]
            ):
                continue
            q = safe_ends(q, row, others, auto.get("apexes", ()), g)
            if q is None or np.max(np.linalg.norm(q - group.points[0], axis=1)) * g < 0.10:
                continue
            new = {
                **row,
                "points": q.round(4).tolist(),
                "positionSource": "automaticPhotoAlignment",
            }
            if compatible(row, new, others, g):
                rows[uid] = new
                edits.append(dict(id=uid, method="align", guide=group.kinds[i]))
                break
    if policy["opticalGain"] < 1:
        touched = {edit["id"] for edit in edits}
        for group, likelihood in zip(groups, prob, strict=True):
            row = group.parent
            if row["id"] in touched or row.get("source") == "candidateValleyBridge":
                continue
            x = group.features
            index = ev.VALLEY_FEATURES.index
            length = x[:, index("length")]
            valid = (
                np.isin(group.kinds, ("aligned", "original", "pivot", "corner_link"))
                & (x[:, index("end_movement")] < 1.25)
                & (length >= 0.73 * length[0])
                & (length <= 1.33 * length[0])
            )
            if not valid[0] or valid.sum() < 3:
                continue
            # A true two-face colour change should retain its sign over the length of
            # the roof seam. Isolated dark objects contribute little to this score.
            signal = x[:, index("medium_consistent")]
            dynamic = np.ptp(signal[valid])
            if dynamic < 5:
                continue
            value = (signal - signal[valid].min()) / dynamic - policy["opticalPenalty"] * x[
                :, index("end_movement")
            ]
            i = int(np.argmax(np.where(valid, value, -100.0)))
            if value[i] - value[0] < policy["opticalGain"] or signal[i] < 10:
                continue
            if x[i, index("fine_consistent")] < 0.80 * x[0, index("fine_consistent")]:
                continue
            # Require another measurement of the same crease, at a wider RGB
            # scale or on the independently trained valley heat field. For a short
            # fold even a small shadow displacement can change its identity.
            distance = np.linalg.norm(group.points - group.points[i], axis=2).max(1) * g
            agreement = []
            for name in ("wide_consistent", "valley_field"):
                channel = x[:, index(name)]
                value2 = (channel - channel[valid].min()) / max(
                    0.001, np.ptp(channel[valid])
                ) - policy["opticalPenalty"] * x[:, index("end_movement")]
                j = int(np.argmax(np.where(valid, value2, -100.0)))
                agreement.append(distance[j])
            movement = distance[0]
            neural_gain = x[i, index("valley_field")] - x[0, index("valley_field")]
            if x[i, index("angle_change")] < 0.975:
                continue
            short = length[0] < 7.0
            if short and (
                movement > 0.78
                or min(agreement) > 0.47
                or likelihood[i] < likelihood[0] - 0.05
                or neural_gain < -0.015
            ):
                continue
            if not short and (movement > 1.45 or agreement[1] > 0.80 or neural_gain <= 0.004):
                continue
            others = [r for r in rows.values() if r["id"] != row["id"]]
            q = safe_ends(group.points[i], row, others, auto.get("apexes", ()), g)
            if q is None or np.linalg.norm(q - group.points[0], axis=1).max() * g < 0.12:
                continue
            new = {**row, "points": q.round(4).tolist(), "positionSource": "continuousFaceContrast"}
            if compatible(row, new, others, g):
                rows[row["id"]] = new
                edits.append(dict(id=row["id"], method="faceAlign"))
    return list(rows.values()), edits


def select_apexes(layer, p, features, score, g, policy):
    prior = layer["apexes"]
    old = {tuple(np.round(r["point"], 4)): r for r in prior}
    selected = [r for r in prior if protected(r)]
    fidx = ev.APEX_FEATURES.index
    # Prefer an exact existing crest tip when the point probability supports both positions.
    tip = (features[:, fidx("ridge_tip")] > 0) | (features[:, fidx("hip_tip")] > 0)
    adjacent = features[:, fidx("ridges_03")] + features[:, fidx("hips_03")]
    ordering = score + 0.035 * tip + 0.015 * np.minimum(adjacent, 3)
    for i in np.argsort(-ordering, kind="stable"):
        key = tuple(np.round(p[i], 4))
        former = old.get(key)
        if score[i] < policy["keepPeak" if former else "newPeak"]:
            continue
        if any(np.linalg.norm(p[i] - r["point"]) * g < 0.75 for r in selected):
            continue
        if former:
            selected.append(former)
            continue
        tag = hashlib.sha256(np.asarray(key, dtype="<f8").tobytes()).hexdigest()[:14]
        selected.append(
            dict(
                id="photo-apex-" + tag,
                point=list(key),
                score=round(float(score[i]), 6),
                source="automaticPhotoPeak",
            )
        )
    return selected


def unpack(raw, names):
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        if tuple(f["features"]) != tuple(names):
            raise ValueError("Unexpected roof feature order")
        return {k: f[k] for k in f.files if k != "features"}


@lru_cache(maxsize=1)
def load(card_raw, vraw, araw, praw, code, extractor, base):
    card = json.loads(card_raw)
    if any(
        card[k] != v
        for k, v in dict(
            version=VERSION,
            parent=base,
            code=code,
            extractor=extractor,
            valley=hashlib.sha256(vraw).hexdigest(),
            apex=hashlib.sha256(araw).hexdigest(),
            placement=hashlib.sha256(praw).hexdigest(),
        ).items()
    ):
        raise ValueError("Automatic roof model does not match the registered weights")
    return (
        card["policy"],
        unpack(vraw, ev.VALLEY_FEATURES),
        unpack(araw, ev.APEX_FEATURES),
        unpack(praw, ev.RELATIVE_FEATURES),
    )


def registered():
    return load(
        REGISTRATION.read_bytes(),
        WEIGHTS["valley"].read_bytes(),
        WEIGHTS["apex"].read_bytes(),
        WEIGHTS["placement"].read_bytes(),
        digest(__file__),
        digest(ev.__file__),
        digest(parent.REGISTRATION),
    )


def scores_for(groups, w, placement, blend):
    result = []
    for group in groups:
        x = group.features
        absolute = probabilities(x, w)
        if group.parent.get("source") == "candidateValleyBridge":
            result.append(absolute)
            continue
        if blend == 0:
            result.append(absolute)
            continue
        relative = probabilities(ev.relative_features(x, x[0]), placement)
        relative[0] = 0.50
        result.append((1 - blend) * absolute + blend * relative)
    return result


def compute(im, roof, g, layers):
    policy, w, aw, placement = registered()
    photo = ev.Photo(im, roof, g)
    groups = ev.valley_groups(photo, layers)
    scores = scores_for(groups, w, placement, policy["placementBlend"])
    lines, edits = correct_valleys(layers, groups, scores, g, policy)
    a = ev.apex_group(photo, layers)
    ps = probabilities(a.features, aw) if len(a.points) else np.empty(0)
    peaks = select_apexes(layers["automatic"], a.points, a.features, ps, g, policy)
    return {**layers["automatic"], "lines": lines, "apexes": peaks, "automaticValleyEdits": edits}


def apply(im, roof, g, graph):
    if graph.get("version") != parent.VERSION or graph.get("checkpointSha256") != digest(
        parent.REGISTRATION
    ):
        raise ValueError("Expected the registered v30.1 drawing")
    revised = compute(im, roof, g, {"automatic": graph, "review": graph["reviewCrests"]})
    return {**revised, "version": VERSION, "checkpointSha256": digest(REGISTRATION)}


def predict(photo, roof, g):
    return apply(photo, roof, g, parent.predict(photo, roof, g))

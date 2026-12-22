"""Score photographed creases directly and reconcile alternative traces of the same valley."""

import hashlib
import io
import json
from functools import lru_cache

import numpy as np

from . import roof_aerial_junctions as parent
from . import seam_valley_evidence as evidence
from . import seam_valley_pairs as pairs
from . import valley_branches

VERSION = "seam-valleys-v30"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
WEIGHTS = REGISTRATION.with_suffix(".npz")
PAIR_WEIGHTS = REGISTRATION.with_name(VERSION + "-pairs.npz")
digest = parent.digest
INDEX = {n: i for i, n in enumerate(evidence.NAMES)}
geometry = parent.parent
TIERS = ("automatic", "review")


def protected(row, ids):
    return (
        row["kind"] != "valley"
        or row["id"] in ids
        or row.get("checked")
        or row.get("humanEdited")
        or row.get("typeSource")
        or row.get("source") not in geometry.guard.VALLEY_SOURCES
        or row.get("positionSource") == "aerialValleyReturn"
    )


def same_fold(p, q, g):
    return geometry.same(p * g, q * g, width=0.78, share=0.42, angle=0.93)


def contacts(row, others, apexes, g):
    p = np.asarray(row["points"])
    nodes = [v["point"] for v in apexes]
    nodes.extend(pt for r in others for pt in r["points"])
    if not nodes:
        return []
    dist = np.linalg.norm(p[:, None] - nodes, axis=2) * g
    return [p[i] for i in (0, 1) if dist[i].min() <= 0.22]


def fit_contacts(line, points, g):
    q = line.copy()
    used = set()
    for original in points:
        distance = np.linalg.norm(q - original, axis=1) * g
        i = int(distance.argmin())
        if distance[i] > 0.34 or i in used:
            return None
        q[i] = original
        used.add(i)
    return q


def score_bundle(pool, weights):
    if not len(pool.points):
        return np.empty(0)
    return valley_branches.probabilities(pool.features, weights)


class Ranked:
    def __init__(self, pool, scores, g, pair_weights=None):
        self.pool, self.prob, self.g = pool, scores, g
        self.by_id = {}
        for i, (kind, group) in enumerate(zip(pool.kinds, pool.groups, strict=True)):
            if kind == "existing":
                self.by_id.setdefault(group, []).append(i)
        self.better = {}
        if pair_weights is not None:
            for originals in self.by_id.values():
                for j in originals:
                    indices = pairs.nearby(pool, j, g)
                    if len(indices):
                        x = pairs.features(pool, scores, j, indices, g)
                        odds = valley_branches.probabilities(x, pair_weights)
                        self.better.update({(j, i): s for i, s in zip(indices, odds, strict=True)})
        if len(scores):
            # At similar scores prefer a complete observed seam over a subsegment.
            self.order = np.argsort(
                -(scores + 0.0025 * np.minimum(pool.features[:, INDEX["length"]], 9)), kind="stable"
            )
        else:
            self.order = []

    def old_index(self, r):
        for j in self.by_id.get(r["id"], ()):
            if np.array_equal(self.pool.points[j].round(4), np.asarray(r["points"]).round(4)):
                return j
        return None

    def joined(self, i, layer):
        """An additional arm must visibly meet a drawn roof junction and have a second endpoint."""
        p = self.pool.points[i]
        nodes = [r["point"] for r in layer.get("apexes", ())]
        nodes.extend(q for r in layer["lines"] for q in r["points"])
        if not nodes:
            return None
        distance = np.linalg.norm(p[:, None] - nodes, axis=2) * self.g
        end, nearest = np.unravel_index(distance.argmin(), distance.shape)
        x = self.pool.features[i]
        other = 1 - end
        tolerance = min(0.44, max(0.24, 1.6 * self.g))
        if distance[end, nearest] > tolerance or x[INDEX["native_coverage"]] < 0.58:
            return None
        if (
            distance[other].min() > tolerance
            and x[INDEX["near_eave"]] > 0.62
            and x[INDEX["native_span"]] < 0.70
        ):
            return None
        q = p.copy()
        q[end] = nodes[nearest]
        if distance[other].min() <= tolerance:
            q[other] = nodes[distance[other].argmin()]
        return q if np.linalg.norm(q[1] - q[0]) * self.g >= 0.85 else None

    def choose(self, layer, policy):
        items = list(layer["lines"])
        locks = geometry.guard.pending(layer)
        edits = []
        used = set()
        touched = set()
        g = self.g
        for i in self.order:
            i = int(i)
            kind = self.pool.kinds[i]
            prob = self.prob[i]
            if prob < min(policy["add"], policy["move"]) - 0.025:
                break
            if kind == "crest" or len(touched) >= policy["limit"]:
                continue
            group = self.pool.groups[i]
            if group in used or (
                kind == "skeleton" and self.pool.features[i, INDEX["native_coverage"]] < 0.55
            ):
                continue
            p = self.pool.points[i]
            near = [
                r
                for r in items
                if r["kind"] == "valley" and same_fold(p, np.asarray(r["points"]), g)
            ]
            if len(near) > 1:
                continue
            prior = near[0] if near else None
            if prior is None:
                if prob < policy["add"]:
                    continue
                q = self.joined(i, layer) if policy.get("joined") else p
                if q is None:
                    continue
                others = items
            else:
                if prob < policy["move"] or prior["id"] in touched or protected(prior, locks):
                    continue
                j = self.old_index(prior)
                if j is None:
                    continue
                evidence = self.better.get((j, i))
                if evidence is not None and evidence < 0.18:
                    continue
                wins_pair = evidence is not None and evidence >= policy.get("pair", 1.04)
                if not wins_pair and prob < self.prob[j] + policy["margin"]:
                    continue
                old = np.asarray(prior["points"])
                q = p if np.sum((p[1] - p[0]) * (old[1] - old[0])) >= 0 else p[::-1]
                if np.linalg.norm(q - old, axis=1).max() * g < 0.24:
                    continue
                others = [r for r in items if r is not prior]
                q = fit_contacts(q, contacts(prior, others, layer.get("apexes", ()), g), g)
                if q is None:
                    continue
                # A shorter line needs a measured stop, or two independently visible endpoints.
                if np.linalg.norm(q[1] - q[0]) < 0.78 * np.linalg.norm(old[1] - old[0]):
                    x = self.pool.features[i]
                    if (
                        kind != "native"
                        or x[INDEX["native_coverage"]] < 0.82
                        or min(x[INDEX["near_eave"]], x[INDEX["corner_distance"]]) > 0.85
                    ):
                        continue
            if geometry.seams.conflict(q, [np.asarray(v["points"]) for v in others], g):
                continue
            if prior:
                new = {**prior, "points": q.round(4).tolist(), "positionSource": "scoredPhotoSeam"}
                items[items.index(prior)] = new
            else:
                h = hashlib.sha256(
                    np.asarray(sorted(q.round(4).tolist()), dtype="<f8").tobytes()
                ).hexdigest()[:14]
                new = dict(
                    id="photo-valley-" + h,
                    kind="valley",
                    points=q.round(4).tolist(),
                    source="scoredPhotoSeam",
                    score=round(float(prob), 6),
                )
                items.append(new)
            used.add(group)
            touched.add(new["id"])
            edits.append(
                dict(
                    id=new["id"],
                    method="replace" if prior else "add",
                    guide=kind,
                    before=prior,
                    score=round(float(prob), 6),
                )
            )
        if policy["veto"] > 0:
            for r in list(items):
                j = self.old_index(r)
                if (
                    j is None
                    or protected(r, locks)
                    or r["id"] in touched
                    or self.prob[j] >= policy["veto"]
                ):
                    continue
                others = [o for o in items if o is not r]
                if contacts(r, others, layer.get("apexes", ()), g):
                    continue
                x = self.pool.features[j]
                if x[INDEX["native_valley"]] > 0.66 or x[INDEX["outlet_alignment"]] > 0.83:
                    continue
                items.remove(r)
                edits.append(
                    dict(
                        id=r["id"],
                        method="withdraw",
                        guide="isolated_weak_seam",
                        before=r,
                        score=round(float(self.prob[j]), 6),
                    )
                )
        return {**layer, "lines": items, "seamValleyEdits": edits}


@lru_cache(maxsize=1)
def loaded(card_raw, weights_raw, code, extractor, parent_sha, pair_raw, pair_code):
    card = json.loads(card_raw)
    if (
        card["version"] != VERSION
        or card["code"] != code
        or card["extractor"] != extractor
        or card["pairExtractor"] != pair_code
        or card["pairWeights"] != hashlib.sha256(pair_raw).hexdigest()
        or card["parent"] != parent_sha
        or card["weights"] != hashlib.sha256(weights_raw).hexdigest()
    ):
        raise ValueError("Aerial seam model differs from registration")
    with np.load(io.BytesIO(weights_raw), allow_pickle=False) as f:
        if list(f["features"]) != list(evidence.NAMES):
            raise ValueError("Unexpected aerial seam feature order")
        weights = {k: f[k] for k in f.files if k != "features"}
    with np.load(io.BytesIO(pair_raw), allow_pickle=False) as f:
        if list(f["features"]) != list(pairs.NAMES):
            raise ValueError("Unexpected alternative placement feature order")
        pair_weights = {k: f[k] for k in f.files if k != "features"}
    return card["policy"], weights, pair_weights


def registered():
    return loaded(
        REGISTRATION.read_bytes(),
        WEIGHTS.read_bytes(),
        digest(__file__),
        digest(evidence.__file__),
        digest(parent.REGISTRATION),
        PAIR_WEIGHTS.read_bytes(),
        digest(pairs.__file__),
    )


def apply(photo, roof, g, graph):
    sha = digest(parent.REGISTRATION)
    if graph.get("version") != parent.VERSION or graph.get("checkpointSha256") != sha:
        raise ValueError("Seam scoring requires the registered v29.1 drawing")
    rules, w, pair_weights = registered()
    layers = {"automatic": graph, "review": graph["reviewCrests"]}
    pool = evidence.pool(photo, roof, g, layers)
    scorer = Ranked(pool, score_bundle(pool, w), g, pair_weights)
    revised = {k: scorer.choose(layer, rules[k]) for k, layer in layers.items()}
    return {
        **revised["automatic"],
        "reviewCrests": revised["review"],
        "version": VERSION,
        "checkpointSha256": digest(REGISTRATION),
    }


def predict(photo, roof, g):
    return apply(photo, roof, g, parent.predict(photo, roof, g))

"""Score complete wing layouts and evidence-bound valley restorations on the original aerial."""

import json
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import roof_fascia_recovery as fascia
from . import roof_joint_topology as parent
from . import roof_wing_assembly as wings

VERSION = "roof-crest-repair-v41"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = parent.DIGEST
KINDS = ("ridge", "hip", "valley", "apex")
joins = parent.joins
segment = parent.physical.segment


def points(graph, kind):
    if kind == "apex":
        return np.array([q["point"] for q in graph["apexes"]]).reshape(-1, 2)
    return np.array([q["points"] for q in graph["lines"] if q["kind"] == kind]).reshape(-1, 2, 2)


def aligned(p, others, g):
    if not len(others):
        return 0.0
    angle, gap, share = segment.distances(p, others, g)
    return float(np.max(angle**45 * np.exp(-((gap / 0.50) ** 2)) * np.minimum(share / 0.82, 1)))


def restore(roof, g, graph, prior):
    """Reconnect earlier independently proposed valleys to real two-face boundaries."""
    wanted = points(graph, "valley")
    candidates = [
        q
        for q in prior["lines"]
        if q["kind"] == "valley"
        and np.linalg.norm(np.diff(q["points"], axis=0)) * g >= 0.75
        and aligned(np.asarray(q["points"]), wanted, g) < 0.68
    ]
    if not candidates:
        return None
    polys = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
    previous = {f["id"]: Polygon(f["ring"], f["holes"]) for f in prior["roofFaces"]}
    existing = np.array([p for _, _, p in segment.fold_spans(polys, g)]).reshape(-1, 2, 2)
    loops = []
    for q in candidates:
        p = np.asarray(q["points"])
        if aligned(p, existing, g) >= 0.64:
            continue
        sides = [previous[k] for k in q["faces"] if k in previous]
        if len(sides) == 2:
            loops.append(min(sides, key=lambda f: f.area).boundary)
    faces = joins.clean_faces(roof, [*(p.boundary for p in polys), *loops], g) if loops else polys
    if len(faces) > 56:
        return None
    native = list(graph["lines"])
    records = []
    for i, j, p in segment.fold_spans(faces, g):
        if np.linalg.norm(p[1] - p[0]) * g < 0.06:
            continue
        best = None
        for line in native + candidates:
            angle, a, b, dist = joins.rails(p, np.asarray(line["points"]), g)
            if angle < 0.984 or a < 0.75 or dist > (0.24 if line in candidates else 0.06):
                continue
            # Prefer an identical existing crest at a competing projection.
            value = angle * a * np.exp(-((dist / 0.2) ** 2)) + (0.12 if line in native else 0)
            if best is None or value > best[0]:
                best = (value, line)
        record = dict(
            id=f"join-{len(records) + 1}",
            faces=[f"face-{i + 1}", f"face-{j + 1}"],
            points=p.round(6).tolist(),
            kind=best[1]["kind"] if best else "unclassified",
            score=best[1].get("score", 0.5) if best else 0.0,
        )
        records.append(record)
    lines = [q for q in records if q["kind"] != "unclassified"]
    if not any(
        q["kind"] == "valley" and aligned(np.asarray(q["points"]), wanted, g) < 0.68 for q in lines
    ):
        return None
    outfaces = []
    for i, p in enumerate(faces):
        centre = p.representative_point()
        source = next(
            (
                f
                for f, shape in zip(graph["roofFaces"], polys, strict=True)
                if shape.buffer(0.002 / g).covers(centre)
            ),
            {},
        )
        outfaces.append(
            {
                **{
                    k: v
                    for k, v in source.items()
                    if k in ("slopeDeg", "planeGradient", "heightReferencePixel", "relativeHeightM")
                },
                **segment.face_data(p, i, g),
            }
        )
    crest = np.array(
        [p for q in lines if q["kind"] in ("ridge", "hip") for p in q["points"]]
    ).reshape(-1, 2)
    peaks = []
    for a in graph["apexes"]:
        d = np.linalg.norm(crest - a["point"], axis=1) * g
        if len(d) and d.min() < 0.035:
            peaks.append({**a, "point": crest[d.argmin()].tolist()})
    return dict(
        roofFaces=outfaces,
        lines=lines,
        apexes=peaks,
        visibleSeams=[q for q in records if q["kind"] == "unclassified"],
    )


def descriptors(im, roof, g, field, graph, current, prior, family):
    prefixes = [
        family == "previous",
        family == "earlier",
        family == "valley-repair",
        "return" in family,
        "aerial" in family or "seams" in family,
        "caps" in family,
        "height" in family,
        "hipped" in family,
        "mixed" in family,
    ]
    shapes = {f["id"]: f for f in graph["roofFaces"]}
    rows = graph["lines"]
    allpts = np.asarray([q["points"] for q in rows]).reshape(-1, 2, 2)
    sizes = np.linalg.norm(np.diff(allpts, axis=1), axis=2).ravel() * g
    coords = np.asarray([q["point"] for q in graph["apexes"]]).reshape(-1, 2)
    photo = parent.parent.parent.photo_profile(im, allpts, g) if len(allpts) else []
    prev = {k: points(current, k) for k in KINDS}
    old = {k: points(prior, k) for k in KINDS}
    peaks = {}
    for i, q in enumerate(rows):
        for p in q["points"]:
            peaks.setdefault(tuple(np.round(p, 4)), []).append(i)
    shape_x = [
        np.log1p(roof.area * g * g),
        roof.area / max(roof.convex_hull.area, 1e-6),
        len(shapes),
        len(rows),
        len(coords),
        *[len(prev[k]) for k in KINDS],
        *[len(old[k]) for k in KINDS],
        *prefixes,
    ]
    features = []
    types = []
    for i, q in enumerate(rows):
        p = allpts[i]
        k = KINDS.index(q["kind"])
        j = [peaks[tuple(t.round(4))] for t in p]
        sides = [shapes.get(a, {}) for a in q["faces"]]
        areas = [s.get("areaM2", 0) for s in sides] or [0]
        slopes = [s.get("slopeDeg", 0.0) for s in sides] or [0.0]
        ev = segment.evidence(p, field, g, [])
        near = [roof.boundary.distance(shapely.Point(x)) * g for x in p]
        features.append(
            [
                *shape_x,
                *[n == k for n in range(4)],
                sizes[i],
                min(near),
                max(near),
                min(map(len, j)),
                max(map(len, j)),
                min(areas),
                max(areas),
                min(slopes),
                max(slopes),
                q.get("score", 0.5),
                *ev,
                *photo[i],
                *[aligned(p, prev[c], g) for c in KINDS[:3]],
                *[aligned(p, old[c], g) for c in KINDS[:3]],
            ]
        )
        types.append(k)
    for a in graph["apexes"]:
        p = np.asarray(a["point"])
        attached = [
            t for t, q in enumerate(rows) if np.linalg.norm(allpts[t] - p, axis=1).min() * g < 0.055
        ]
        crest = [i for i in attached if rows[i]["kind"] in ("hip", "ridge")]
        d = roof.boundary.distance(shapely.Point(p)) * g
        # Same feature slots allow one portable estimator per kind and consistent
        # ordering of drawn lines and high points across candidate layouts.
        ev = [float(field.at(i, p[None])[0]) for i in range(7)]
        optical = np.mean([photo[j] for j in crest], axis=0) if crest else np.zeros(12)
        features.append(
            [
                *shape_x,
                0,
                0,
                0,
                1,
                max((sizes[t] for t in crest), default=0),
                d,
                d,
                len(crest),
                len(attached),
                sum(rows[t]["kind"] == "ridge" for t in crest),
                sum(rows[t]["kind"] == "hip" for t in crest),
                0,
                0,
                a.get("score", 0.5),
                *ev,
                0,
                0,
                0,
                0,
                0,
                *optical,
                *[
                    float(np.min(np.linalg.norm(h["apex"] - p, axis=1), initial=50) * g)
                    for h in (prev, old)
                ],
                0,
                0,
                0,
                0,
            ]
        )
        types.append(3)
    return np.asarray(features, dtype=np.float32), np.array(types, dtype=int)


def candidates(im, roof, g, field, base, prior):
    all_graphs = [("previous", base)]
    repair = restore(roof, g, base, prior)
    if repair is not None:
        all_graphs.append(("valley-repair", repair))
    if any(aligned(p, points(base, "valley"), g) < 0.68 for p in points(prior, "valley")):
        all_graphs.append(("earlier", prior))
    e = parent.plane.evidence(field, roof, g)
    all_graphs.extend(wings.hypotheses(im, e, field))
    out = []
    seen = set()
    for name, graph in all_graphs:
        signature = tuple(
            (q["kind"], tuple(np.round(q["points"], 2).ravel())) for q in graph["lines"]
        )
        signature = (
            signature,
            tuple(tuple(np.round(a["point"], 2)) for a in graph["apexes"]),
            tuple(round(f["areaM2"], 3) for f in graph["roofFaces"]),
        )
        if signature in seen:
            continue
        seen.add(signature)
        x, kind = descriptors(im, roof, g, field, graph, base, prior, name)
        out.append((name, graph, x, kind))
    return layout_agreement(out, g)


def layout_agreement(opts, g):
    """Measure repeatability across different geometric constructions on the same image."""
    pools = {}
    for name, graph, _, _ in opts:
        if "-" not in name or name == "valley-repair":
            continue
        family = "fascia" if "fascia" in name else name.split("-")[1]
        pool = pools.setdefault(family, {k: [] for k in KINDS})
        for k in KINDS:
            pool[k].extend(points(graph, k))
    bank = [
        {
            k: np.unique(np.round(v, 4).reshape((-1, 2) if k == "apex" else (-1, 2, 2)), axis=0)
            for k, v in d.items()
        }
        for d in pools.values()
    ]
    out = []
    for name, graph, x, kinds in opts:
        size, vote = [], []
        for q in graph["lines"]:
            p = np.asarray(q["points"])
            size.append(np.linalg.norm(p[1] - p[0]) * g)
            vote.append(np.mean([aligned(p, b[q["kind"]], g) for b in bank]) if bank else 0.0)
        for q in graph["apexes"]:
            p = np.asarray(q["point"])
            size.append(0.0)
            vote.append(
                np.mean(
                    [
                        np.exp(
                            -(
                                (
                                    g
                                    * np.linalg.norm(b["apex"] - p, axis=1).min(initial=np.inf)
                                    / 0.42
                                )
                                ** 2
                            )
                        )
                        for b in bank
                    ]
                )
                if bank
                else 0.0
            )
        if len(x):
            x = np.column_stack([x, size, vote])
        out.append((name, graph, x, kinds))
    return out


def identity():
    return dict(
        engine=DIGEST(__file__),
        wings=DIGEST(wings.__file__),
        observedEnds=DIGEST(fascia.__file__),
        parent=DIGEST(parent.CARD),
        geometry=DIGEST(wings.envelope.__file__),
        profiles=DIGEST(wings.cuts.__file__),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def load(raw, hashes):
    card = json.loads(raw)
    if card["version"] != VERSION or card["sha256"] != dict(hashes):
        raise ValueError("Joint crest model changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        heads = [{n.split("_", 1)[1]: f[n] for n in f if n.startswith(k + "_")} for k in KINDS]
    return card, heads


def registered():
    parent.registered()
    return load(CARD.read_bytes(), tuple(identity().items()))


def probabilities(x, kind, heads):
    p = np.zeros(len(kind))
    for k, h in enumerate(heads):
        use = kind == k
        if use.any():
            p[use] = np.clip(parent.plane.rank.tree_scores(np.asarray(x)[use], h), 0, 1)
    return p


def decisions(name, kind, p, graph, thresholds, g):
    keep = np.ones(len(p), bool)
    if name in ("previous", "earlier", "valley-repair"):
        return keep
    for i, typ in enumerate(kind):
        keep[i] = p[i] >= thresholds[typ]
    for i, line in enumerate(graph["lines"]):
        p0, p1 = np.asarray(line["points"])
        if np.linalg.norm(p1 - p0) * g < max(0.60, 3 * g):
            keep[i] = False
    crest = np.array(
        [
            v
            for ok, q in zip(keep, graph["lines"], strict=False)
            if ok and q["kind"] in ("ridge", "hip")
            for v in q["points"]
        ]
    ).reshape(-1, 2)
    for i, a in enumerate(graph["apexes"]):
        keep[len(graph["lines"]) + i] &= bool(
            len(crest) and np.linalg.norm(crest - a["point"], axis=1).min() < 0.008
        )
    return keep


def supported_scores(name, graph, x, kinds, probability, base, strength):
    """A multi-wing roof with no incumbent crest also has direct evidence from opposing eaves."""
    if (
        not strength
        or name in ("previous", "earlier", "valley-repair")
        or not len(x)
        or any(q["kind"] in ("ridge", "hip") for q in base["lines"])
    ):
        return probability
    x = np.asarray(x)
    if x[0, 1] > 0.96 or x[0, 2] < 3:
        return probability
    result = probability.copy()
    # Features 48–59 are native optical profiles, defined in descriptors; the
    # final two columns contain metric length and agreement between constructions.
    persistence = x[:, -1]
    chord = np.clip((x[:, -2] - 0.65) / 4.0, 0.0, 1.0)
    contrast = np.clip(4 * (x[:, 49] + x[:, 53]), 0, 1)
    mask = kinds == 0
    result[mask] += strength * (0.35 + 0.65 * contrast[mask]) * chord[mask] * persistence[mask]
    fascia = "fascia" in name
    if fascia:
        result[mask] += strength * 0.22 * chord[mask] * contrast[mask]
    # Opposing pitched facets identify a trough. Native contrast and continuity
    # with an earlier trough can support it on a roof with missing crest labels.
    trough = kinds == 2
    overlap = np.maximum(x[:, 62], x[:, 65])
    result[trough] += (
        strength
        * chord[trough]
        * (0.24 + 0.76 * overlap[trough])
        * (0.35 * contrast[trough] + 0.65 * persistence[trough])
    )
    crest = [
        (np.asarray(line["points"]), result[i])
        for i, line in enumerate(graph["lines"])
        if line["kind"] == "ridge" and chord[i] > 0.25
    ]
    for i, peak in enumerate(graph["apexes"], start=len(graph["lines"])):
        support = max(
            (
                score
                for pts, score in crest
                if np.linalg.norm(pts - peak["point"], axis=1).min() < 0.008
            ),
            default=0.0,
        )
        end_wall = np.exp(-((x[i, 27] / 1.25) ** 2)) if fascia else 0.0
        evidence = persistence[i] + end_wall * (0.35 + 0.35 * contrast[i])
        result[i] += strength * min(1, 2.5 * support) * evidence
    return np.clip(result, 0, 1)


def earlier_valleys(opts, g):
    prior = next((graph for name, graph, _, _ in opts if name == "earlier"), None)
    if prior is None:
        return []
    existing = points(opts[0][1], "valley")
    return [
        p
        for p in points(prior, "valley")
        if aligned(p, existing, g) < 0.68 and np.linalg.norm(p[1] - p[0]) * g >= 0.75
    ]


def retention(earlier, graph, keep, g):
    drawn = np.array(
        [
            q["points"]
            for ok, q in zip(keep, graph["lines"], strict=False)
            if ok and q["kind"] == "valley"
        ]
    ).reshape(-1, 2, 2)
    strength = 0.0
    for p in earlier:
        if not len(drawn):
            continue
        angle, gap, share = segment.distances(p, drawn, g)
        target = np.linalg.norm(p[1] - p[0])
        length = np.linalg.norm(drawn[:, 1] - drawn[:, 0], axis=1)
        agreement = np.minimum(length / target, target / np.maximum(length, 1.0e-8)) * share
        strength += np.max(np.exp(-((gap / 0.38) ** 2)) * angle**50 * agreement)
    return float(strength)


def eligible_layout(name, base):
    # A full wing reconstruction addresses a missing crest network. An
    # established network can still have a trough restored on its own faces.
    return name in ("previous", "valley-repair", "earlier") or not (
        len(points(base, "ridge")) or len(base["apexes"])
    )


def release(opts, probs, policy, g):
    choices = []
    earlier = earlier_valleys(opts, g)
    for (name, graph, x, kinds), p in zip(opts, probs, strict=True):
        p = supported_scores(name, graph, x, kinds, p, opts[0][1], policy["wingSupport"])
        keep = decisions(name, kinds, p, graph, policy["thresholds"], g)
        quality = np.zeros(4)
        for k in range(4):
            t = (kinds == k) & keep
            quality[k] = (p[t] - (1 - p[t]) * policy["extraCost"][k]).sum()
        if (
            name != "previous"
            and len(opts[0][1]["lines"])
            and not len(points(graph, "ridge"))
            and len(points(opts[0][1], "ridge"))
        ):
            quality[0] -= 0.5
        score = quality @ policy["weights"]
        score += policy["retention"] * retention(earlier, graph, keep, g)
        if name != "previous":
            score -= policy["margin"]
        # Require a spatially supported alternative for a previously accepted
        # valley that would otherwise disappear in a whole-layout switch.
        if name not in ("previous", "earlier", "valley-repair"):
            out = np.asarray(
                [
                    q["points"]
                    for i, q in enumerate(graph["lines"])
                    if keep[i] and q["kind"] == "valley"
                ]
            ).reshape(-1, 2, 2)
            for i, line in enumerate(opts[0][1]["lines"]):
                if line["kind"] == "valley" and aligned(np.asarray(line["points"]), out, g) < 0.55:
                    score -= policy["valleyLoss"] * probs[0][i]
        if policy.get("protectEstablished", False) and not eligible_layout(name, opts[0][1]):
            score = -np.inf
        choices.append((score, keep))
    index = int(np.argmax([q[0] for q in choices]))
    return index, choices[index][1]


def materialize(name, graph, keep, support=None):
    n = len(graph["lines"])

    def selected(q, i):
        if support is None or name in ("previous", "earlier", "valley-repair"):
            return q
        return {**q, "score": round(float(support[i]), 5)}

    lines = [selected(q, i) for i, q in enumerate(graph["lines"]) if keep[i]]
    peaks = [selected(q, n + i) for i, q in enumerate(graph["apexes"]) if keep[n + i]]
    seams = [
        *graph.get("visibleSeams", []),
        *[{**q, "kind": "unclassified"} for i, q in enumerate(graph["lines"]) if not keep[i]],
    ]
    return {
        **graph,
        "lines": lines,
        "apexes": peaks,
        "visibleSeams": seams,
        "version": VERSION,
        "layout": name,
        "status": "wing crest geometry trial",
        "jointLayout": name,
        "source": "aerial",
        "checkpointSha256": DIGEST(CARD),
        "faceAudit": dict(openFolds=0, uncertainBoundaries=len(seams), status="candidate"),
    }


def select_drawing(opts, heads, policy, g):
    ps = [probabilities(o[2], o[3], heads) for o in opts]
    base = opts[0][1]
    if (
        not base["apexes"]
        and not any(q["kind"] in ("ridge", "hip") for q in base["lines"])
        and len(base["roofFaces"]) >= 3
    ):
        policy = {**policy, **policy.get("crestlessPolicy", {})}
    selected = (
        fascia.choose(opts, ps, g, policy["photographedReturns"])
        if policy.get("photographedReturns")
        else None
    )
    if selected is not None:
        _, i, keep, support = selected
    else:
        i, keep = release(opts, ps, policy, g)
        name, graph, x, kinds = opts[i]
        support = supported_scores(name, graph, x, kinds, ps[i], base, policy["wingSupport"])
    result = materialize(opts[i][0], opts[i][1], keep, support)
    suggestion = fascia.review(opts, ps, g)
    if suggestion is not None:
        j, mask, support = suggestion
        result["crestReview"] = {
            **materialize(opts[j][0], opts[j][1], mask, support),
            "status": "photographed gable proposal for review",
        }
    return result


def complete(im, roof, g, field, base, prior):
    card, heads = registered()
    return select_drawing(candidates(im, roof, g, field, base, prior), heads, card["policy"], g)


def predict(im, roof, g):
    field = parent.plane.field_model.infer(im, roof, g)
    earlier = joins.aerial.predict(im, roof, g)
    plane = parent.plane.predict(im, roof, g, field=field)
    first = parent.parent.parent.parent.classify(
        joins.choose(im, roof, g, earlier, plane, field), roof, g, field
    )
    prior = parent.parent_drawing(im, roof, g, field, earlier, first)
    base = parent.complete(im, roof, g, field, prior, earlier)
    return complete(im, roof, g, field, base, prior)

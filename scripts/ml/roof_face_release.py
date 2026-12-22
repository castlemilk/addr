"""Retain registered folds and admit new face-bound edges only with independent support."""

import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from . import direct_roof_crests as crest
from . import roof_segment_model as trial
from .valley_branches import probabilities

VERSION = "roof-faces-v32.1"
CARD = trial.CARD.with_name(VERSION + ".json")
FILES = {k: CARD.with_name(VERSION + "-" + k + ".npz") for k in (*trial.KINDS, "apex", "faces")}
digest = trial.baseline.digest


def implied(roof, base, g):
    tips = []
    lines = []
    for row in base["lines"]:
        p = np.array(row["points"], dtype=float)
        for j in (0, 1):
            pt = Point(p[j])
            near = nearest_points(pt, roof.boundary)[1]
            if pt.distance(near) * g <= 0.50:
                p[j] = np.array(near.coords[0]) + 0.02 / g * trial.network.unit(
                    np.array(near.coords[0]) - p[1 - j]
                )
            else:
                shared = [q for q in tips if np.linalg.norm(q - p[j]) * g <= 0.25]
                if shared:
                    p[j] = min(shared, key=lambda q: np.linalg.norm(q - p[j]))
                tips.append(p[j].copy())
        if np.linalg.norm(p[1] - p[0]) * g > 0.02:
            lines.append(LineString(p))
    return trial.partition(roof, lines, g, 0.85)


def coincide(q, pts, g):
    if not len(pts):
        return False
    angle, sep, overlap = trial.distances(q, pts, g)
    return bool(((angle > 0.95) & (sep < 0.69) & (overlap > 0.40)).any())


def features(im, roof, g, base, raw, *, training=False):
    f = trial.field_model.infer(im, roof, g)
    optical = trial.layouts.ImageEdges(im, roof, g)
    faces = [Polygon(r["ring"], r["holes"]) for r in raw["roofFaces"]]
    original = [*raw["visibleSeams"], *[r for r in raw["lines"] if r.get("faces")]]
    bounds = [
        dict(
            id=f"wall-{j}",
            points=p.tolist(),
            faces=[f"face-{left + 1}", f"face-{right + 1}"],
            family="wall",
        )
        for j, (left, right, p) in enumerate(trial.fold_spans(faces, g))
    ]
    bank = crest.candidates(im, roof, g, crest.registered(crest.REGISTRATION.read_bytes())[0])
    for k in trial.KINDS:
        for i, row in enumerate(sorted(bank[k], key=lambda r: -r["score"])[:10]):
            bounds.append(
                {**row, "id": f"native-{k}-{i}", "family": "native", "faces": [], "kind": k}
            )
    for i, row in enumerate(optical.seams):
        bounds.append({**row, "id": f"photo-{i}", "family": "optical", "faces": []})
    # A return can traverse two faces before reaching the eave. Propose the
    # full collinear span while retaining its junction in the subdivision.
    segments = np.array([r["points"] for r in original]).reshape(-1, 2, 2)
    for i, p in enumerate(segments):
        for j in range(i):
            q = segments[j]
            gap = np.linalg.norm(p[:, None] - q, axis=2) * g
            a, b = np.unravel_index(gap.argmin(), gap.shape)
            if (
                gap[a, b] < 0.45
                and trial.network.unit(p[1 - a] - p[a]) @ trial.network.unit(q[1 - b] - q[b])
                < -0.985
            ):
                bounds.append(
                    dict(
                        id=f"joined-{i}-{j}",
                        points=[p[1 - a].tolist(), q[1 - b].tolist()],
                        faces=[],
                        family="joined",
                    )
                )
    wall_count = sum(r["family"] == "wall" for r in bounds)
    inherent = implied(roof, base, g)
    old_axes = np.asarray([r["points"] for r in base["lines"]]).reshape(-1, 2, 2)
    old_pts = np.asarray([r["point"] for r in base["apexes"]]).reshape(-1, 2)
    spans = np.asarray([r["points"] for r in bounds]).reshape(-1, 2, 2)
    photo = optical.matches(spans)
    strength = optical.support(spans)
    gx = np.linalg.norm(f.maps[:2, f.mask], axis=0)
    summary = np.r_[
        np.percentile(gx, [25, 50, 75]) if len(gx) else [0, 0, 0],
        np.ptp(f.maps[2, f.mask]) if f.mask.any() else 0,
        np.mean(f.maps[3:6, :, :][:, f.mask], axis=1) if f.mask.any() else [0, 0, 0],
        np.log1p(roof.area * g * g),
        len(faces),
        len(inherent),
        len(base["lines"]),
        len(optical.seams),
        np.mean(strength[:wall_count]) if wall_count else 0,
        min(v.area for v in faces) / roof.area,
    ]
    options = {k: [] for k in (*trial.KINDS, "apex")}
    all_strokes = []
    for j, (row, p) in enumerate(zip(bounds, spans, strict=True)):
        q = trial.evidence(p, f, g, base["lines"])
        if q[9] < 0.7:
            continue
        response = np.zeros(3)
        proposed = row.get("kind")
        if proposed in trial.KINDS:
            response[trial.KINDS.index(proposed)] = row.get("score", 0)
        appearance = q.copy()
        appearance[6:9] = 0
        extended = np.r_[
            appearance,
            photo[j],
            strength[j],
            summary,
            response,
            [row["family"] == family for family in ("wall", "native", "optical", "joined")],
        ]
        prior = q[6:9].argmax()
        if q[6 + prior] > 0.75:
            kind = trial.KINDS[prior]
        elif row.get("kind"):
            kind = row["kind"]
        elif q[1] < -0.055:
            kind = "ridge" if q[2] < 0.10 else "hip"
        else:
            kind = "valley" if q[0] > 0.03 else "seam"
        if row["family"] == "wall":
            all_strokes.append(dict(points=p.tolist(), kind=kind))
        if training or not coincide(p, old_axes, g):
            for k in trial.KINDS:
                options[k].append((row, extended))
    nodes = list(trial.peak_candidates(f, roof, g, all_strokes, base["apexes"]))
    candidates = [(p, x, False) for p, x in nodes]
    for point in bank["apex"]:
        p = np.asarray(point["point"])
        near = min(nodes, key=lambda r: np.linalg.norm(r[0] - p), default=None)
        x = (
            near[1].copy()
            if near is not None and np.linalg.norm(near[0] - p) * g < 1.15
            else np.zeros(11)
        )
        x[0] = f.at(6, p[None])[0]
        x[1] = f.at(2, p[None])[0] * 4
        candidates.append((p, x, True))
    for p, x, native in candidates:
        if not training and len(old_pts) and np.min(np.linalg.norm(old_pts - p, axis=1)) * g < 0.70:
            continue
        x = x.copy()
        x[9] = 0
        agreement = max(
            [
                r["score"]
                * np.exp(-0.5 * (np.linalg.norm(np.subtract(p, r["point"])) * g / 0.52) ** 2)
                for r in bank["apex"]
            ]
            or [0]
        )
        options["apex"].append((dict(point=p.tolist()), np.r_[x, summary, native, agreement]))
    return inherent, faces, summary, options


def sample_scores(opts, w):
    if not opts:
        return []
    return probabilities(np.array([x for _, x in opts]), w)


def compute(im, roof, g, base, raw, config):
    w, cut = config
    prior, faces, size, opts = features(im, roof, g, base, raw)
    adopt = (
        probabilities(size[None], w["faces"])[0] >= cut["faces"] or len(prior) == len(faces) == 1
    )
    if not adopt:
        faces = prior
    rows = [{**r, "faces": []} for r in base["lines"]]
    peaks = list(base["apexes"])
    # The earlier detector keeps its geometry and type. Store an association
    # to the face wall only when it supports most of the original span.
    boundaries = {i: p.boundary for i, p in enumerate(faces)}
    for r in rows:
        line = LineString(r["points"])
        if not line.length:
            continue
        incident = [
            f"face-{i + 1}"
            for i, e in boundaries.items()
            if line.intersection(e.buffer(0.42 / g)).length >= 0.75 * line.length
        ]
        if len(incident) >= 2:
            r["faces"] = incident
    additions = []
    for k in trial.KINDS:
        for (row, _), score in zip(opts[k], sample_scores(opts[k], w[k]), strict=True):
            if score >= cut[k]:
                additions.append((float(score), k, row))
    taken = set()
    axes = [np.asarray(r["points"]) for r in rows]
    for score, k, row in sorted(additions, key=lambda a: -a[0]):
        p = np.asarray(row["points"])
        if row["id"] in taken or coincide(p, np.array(axes), g):
            continue
        line = LineString(p)
        incident = [
            f"face-{i + 1}"
            for i, edge in boundaries.items()
            if line.intersection(edge.buffer(0.42 / g)).length >= 0.75 * line.length
        ]
        rows.append(
            {
                **row,
                "faces": incident if len(incident) >= 2 else [],
                "kind": k,
                "score": round(score, 5),
                "source": "learnedAdditionalFold",
            }
        )
        axes.append(p)
        taken.add(row["id"])
    scores = sample_scores(opts["apex"], w["apex"])
    for j in np.argsort(-np.asarray(scores)):
        r, _ = opts["apex"][j]
        p = np.asarray(r["point"])
        if scores[j] < cut["apex"]:
            break
        if all(np.linalg.norm(p - a["point"]) * g > 0.70 for a in peaks):
            peaks.append(
                {
                    **r,
                    "id": f"face-summit-{j}",
                    "score": round(float(scores[j]), 5),
                    "source": "verifiedFaceVertex",
                }
            )
    visible = []
    # Retain the geometry of every partition boundary, even when it has no
    # type. The reviewer can distinguish that case from an unclosed old fold.
    for i, j, p in trial.fold_spans(faces, g):
        if np.linalg.norm(p[1] - p[0]) * g >= 0.25 and not coincide(p, np.array(axes), g):
            visible.append(
                dict(
                    id="boundary-" + str(len(visible) + 1),
                    points=p.round(6).tolist(),
                    faces=[f"face-{i + 1}", f"face-{j + 1}"],
                )
            )
    union = unary_union(faces)
    if (
        union.symmetric_difference(roof).area / roof.area > 1e-6
        or abs(sum(p.area for p in faces) - union.area) / roof.area > 1e-6
    ):
        raise ValueError("Release partition fails coverage or overlap")
    return dict(
        version=VERSION,
        status="predicted",
        lines=rows,
        apexes=peaks,
        roofFaces=[trial.face_data(p, i, g) for i, p in enumerate(faces)],
        visibleSeams=visible,
        faceAudit=dict(
            coverage=1,
            uncertainBoundaries=len(visible),
            openFolds=sum(not r["faces"] for r in rows),
            layout=raw["faceAudit"]["layout"] if adopt else "earlier folds",
            status="single_region" if len(faces) == 1 else "segmented",
        ),
    )


@lru_cache(maxsize=1)
def registered(raw, code, parent, weights):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["code"] != code
        or card["parent"] != parent
        or card["weights"] != dict(weights)
    ):
        raise ValueError("Face release and registration differ")
    out = {}
    for k, p in FILES.items():
        with np.load(p, allow_pickle=False) as f:
            out[k] = dict(f)
    return out, card["thresholds"]


def config():
    return registered(
        CARD.read_bytes(),
        digest(__file__),
        digest(trial.CARD),
        tuple((k, digest(f)) for k, f in FILES.items()),
    )


def predict(im, roof, g):
    base = trial.baseline.predict(im, roof, g)
    policy, weights = trial.registered(
        trial.CARD.read_bytes(),
        *[
            digest(p)
            for p in (
                trial.__file__,
                trial.field_model.__file__,
                trial.network.__file__,
                trial.layouts.__file__,
                trial.field_model.WEIGHTS,
                trial.baseline.REGISTRATION,
            )
        ],
    )
    raw = trial.compute(im, roof, g, base, policy, weights)
    return {**compute(im, roof, g, base, raw, config()), "checkpointSha256": digest(CARD)}

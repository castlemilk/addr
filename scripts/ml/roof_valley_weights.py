"""Use the edited neural valley output on visible creases, with optional earlier-flight evidence."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit
from shapely.geometry import LineString

from . import direct_valley_inference as direct
from . import fold_retrace as optical
from . import fold_valleys as specialist
from . import roof_crest_detail as encoder
from . import roof_fold_junctions as parent
from . import roof_point_folds as planes
from . import roof_valley_network as seams
from . import valley_branches as branches
from .direct_valleys import roof_chip

VERSION = "learned-valley-weights-v24"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
PHOTO = (
    "centre",
    "shaft",
    "weak_shaft",
    "direction",
    "tips",
    "corner_bisector",
    "outlet_gap",
    "opposite_junction",
    "valley_skeleton",
    "convex_skeleton",
    "interior_skeleton",
    *(f"encoder_shaft_{i}" for i in range(28)),
    *(f"encoder_ends_{i}" for i in range(28)),
)
SECTION = (
    "available",
    "trough_rise",
    "crest_drop",
    "grade",
    "centre_offset",
    "noise",
    "gain",
    "trough_over_noise",
)
HEIGHT = tuple(mode + "_" + f for mode in ("native", "aligned") for f in SECTION)


def hidden(x, params):
    x = (x - params["mean"]) / params["scale"]
    for i in (0, 1):
        x = np.maximum(x @ params[f"w{i}"] + params[f"b{i}"], 0)
    return x


def sketch(roof, raw, g):
    simple, concave, _, convex = branches._outline(roof, g)
    skeleton = branches._skeleton(simple, np.asarray(roof.bounds[:2]), g)

    def starts(corners):
        if not len(corners):
            return np.zeros(len(skeleton), bool)
        return np.linalg.norm(skeleton[:, :, None] - corners, axis=3).min(axis=(1, 2)) * g < 0.32

    valley, hip = starts(concave), starts(convex)
    evidence = [
        branches._alignment(raw, skeleton[use], g) for use in (valley, hip, ~(valley | hip))
    ]
    return np.column_stack(evidence)


def observations(photo, roof, g):
    raw, rgb = optical.extract(photo, roof, g)
    if not len(raw):
        return raw, raw, np.empty((0, 32)), np.empty((0, len(PHOTO)))
    _, u, _ = optical._directions(raw)
    chip, origin, step = roof_chip(photo, roof, g)
    heat = direct.fields(chip, direct.deployed()[0])
    xy = ((raw - origin) / step - 0.5) / 2
    samples = xy[:, :1] + np.linspace(0.12, 0.88, 9)[None, :, None] * (xy[:, 1:] - xy[:, :1])
    shaft = direct.sample(heat[1], samples)
    angle = (
        direct.sample(heat[3], samples) * (u[:, 0] ** 2 - u[:, 1] ** 2)[:, None]
        + direct.sample(heat[4], samples) * (2 * u[:, 0] * u[:, 1])[:, None]
    )
    corners = direct.receivers(roof, g)
    fmap = encoder.hidden(chip, encoder.deployed(encoder.REGISTRATION.read_bytes())[0])
    optical_features = np.stack([direct.sample(ch, samples) for ch in fmap], axis=-1)
    affinity = np.zeros(len(raw))
    outlet_gap = np.full(len(raw), 4.0)
    joins = np.zeros(len(raw))
    for i, p in enumerate(raw):
        distances = np.linalg.norm(raw[:, :, None] - p[None, None, :], axis=3).min(1) * g
        oblique = np.abs(u @ u[i]) < 0.9
        for end in (0, 1):
            inward = u[i] if end == 0 else -u[i]
            for corner, bisector in corners:
                d = np.linalg.norm(p[end] - corner) * g
                cos = max(0.0, float(inward @ bisector))
                strength = np.exp(-d / 1.05) * cos**6
                if strength > affinity[i]:
                    affinity[i] = strength
                    outlet_gap[i] = min(d, 4.0)
                    joins[i] = np.exp(-min(distances[oblique, 1 - end], default=6) / 0.75)
    cols = np.column_stack(
        (
            direct.sample(heat[0], samples[:, 2:-2]).max(1),
            shaft.mean(1),
            np.quantile(shaft, 0.2, axis=1),
            angle.mean(1),
            direct.sample(heat[2], xy).mean(1),
            affinity,
            outlet_gap,
            joins,
            sketch(roof, raw, g),
            optical_features[:, 2:-2].mean(1),
            optical_features[:, [0, -1]].mean(1),
        )
    )
    landed = [direct.bound_line(p, roof, g, corners) for p in raw]
    keep = np.array([v is not None for v in landed])
    x = specialist.features(photo, roof, g, raw, rgb)
    return (
        raw[keep],
        np.array([v for v in landed if v is not None]).reshape(-1, 2, 2),
        hidden(x[keep], specialist.checkpoint()[0]),
        cols[keep],
    )


def section_features(f):
    if f is None:
        return np.zeros(len(SECTION))
    rise = min(-f.left, f.right)
    return np.clip(
        [
            1,
            rise,
            min(f.left, -f.right),
            abs(f.grade),
            abs(f.offset),
            f.residual,
            f.gain,
            rise / (0.06 + f.residual),
        ],
        [-1, -2, -2, 0, 0, 0, -1, -8],
        [1, 2, 2, 1.5, 1, 1, 1, 8],
    )


def height_features(photo, roof, g, raw, xyz):
    out = np.zeros((len(raw), len(HEIGHT)), dtype=np.float32)
    if xyz is None or not len(xyz) or not len(raw):
        return out
    frame = parent.Evidence(photo, roof, g, xyz, None)
    for i, p in enumerate(raw * g):
        f = planes.fit(xyz, p, width=1.25, search=0.56)
        shift = frame.shift(p)
        aligned = (
            planes.fit(xyz, p + shift, width=1.25, search=0.56)
            if shift is not None and np.linalg.norm(shift) > 0.12
            else f
        )
        out[i] = np.r_[section_features(f), section_features(aligned)]
    return out


def probabilities(h, photo, height, weights):
    logits = h @ weights["w2"] + weights["b2"]
    photo_logit = logits[:, 1] - np.logaddexp(logits[:, 0], logits[:, 2])
    photo_logit += ((photo - weights["photo_mean"]) / weights["photo_scale"]) @ weights["photo_w"]
    return expit(photo_logit + height @ weights["height_w"])


def release_weights(path):
    card = json.loads(path.read_bytes())
    if (
        card["version"] != VERSION
        or card["baseHead"] != specialist.checkpoint()[1]
        or card["cnn"] != file_hash(direct.REGISTRATION)
        or card["encoder"] != file_hash(encoder.REGISTRATION)
        or tuple(card["photoFeatures"]) != PHOTO
        or tuple(card["heightFeatures"]) != HEIGHT
        or card["parent"] != file_hash(parent.REGISTRATION)
        or card["inference"] != file_hash(__file__)
    ):
        raise ValueError("Valley weights differ from their registered inputs")
    data = path.with_name(card["weightsFile"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != card["sha256"]:
        raise ValueError("Valley output weights failed checksum")
    return card, load_weights(data)


@lru_cache(maxsize=2)
def load_weights(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as src:
        weights = dict(src)
    expected = {
        "w2": (32, 3),
        "b2": (3,),
        "photo_w": (len(PHOTO),),
        "photo_scale": (len(PHOTO),),
        "photo_mean": (len(PHOTO),),
        "height_w": (len(HEIGHT),),
    }
    if any(
        weights[k].shape != shape or not np.isfinite(weights[k]).all()
        for k, shape in expected.items()
    ) or np.any(weights["photo_scale"] <= 0):
        raise ValueError("Invalid valley tensor")
    original = specialist.checkpoint()[0]
    for name in ("w2", "b2"):
        if not np.array_equal(weights[name][..., [0, 2]], original[name][..., [0, 2]]):
            raise ValueError("The rival outputs of the specialist changed")
    return weights


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equivalent(a, b, g):
    u, length = parent.geometry.unit(a)
    v, other_length = parent.geometry.unit(b)
    if abs(u @ v) < 0.975 or min(length, other_length) < 0.65 * max(length, other_length):
        return False
    return np.linalg.norm(parent.oriented(a, b) - b, axis=1).max() * g < 0.60


VALLEY_SOURCES = {
    "directValleyNet",
    "opticalValleyNet",
    "opticalValleyAlignment",
    "pairedRidgeReturns",
    "roofValleyRecovery",
}


def pending(layer):
    return {
        k
        for field in ("parallelChecks", "disputedPairs")
        for pair in layer.get(field, [])
        for k in pair["lines"]
    }


def comparisons(layer, raw, landed, roof, g):
    """Gather alternative image observations for each existing machine valley."""
    lines = layer["lines"]
    points = [np.asarray(r["points"]) for r in lines]
    apexes = [np.asarray(a["point"]) for a in layer.get("apexes", [])]
    protected = pending(layer)
    matches = {}
    safe_roof = roof.buffer(0.0001)
    lengths, units, _ = optical._directions(landed)
    for i, item in enumerate(lines):
        if (
            item["kind"] != "valley"
            or item.get("source") not in VALLEY_SOURCES
            or item.get("typeSource")
            or item["id"] in protected
        ):
            continue
        old = points[i]
        neighbours = [q for j, q in enumerate(points) if j != i]
        connected = np.asarray(
            [
                any(np.linalg.norm(t - p) * g <= 0.18 for q in neighbours for t in q)
                or any(np.linalg.norm(a - p) * g <= 0.18 for a in apexes)
                for p in old
            ]
        )
        u, length = parent.geometry.unit(old)
        n = parent.geometry.perpendicular(u)
        near = []
        extensions = []
        for j in np.flatnonzero(abs(units @ u) > 0.989):
            p = parent.oriented(landed[j], old)
            at = (p - old[0]) @ u
            overlap = max(0, min(length, at[1]) - max(0, at[0]))
            if (
                overlap < 0.56 * length
                or overlap < 0.40 * lengths[j]
                or max(abs((p - old[0]) @ n)) * g > 0.39
            ):
                continue
            near.append(int(j))
            # Retain every joined endpoint. Extending a free tip requires the
            # actual photographed segment to continue almost all the way there.
            observed = parent.oriented(raw[j], old)
            target = old.copy()
            for tip, reach in enumerate((-at[0] * g, (at[1] - length) * g)):
                displacement = np.linalg.norm(p[tip] - observed[tip]) * g
                if (
                    not connected[tip]
                    and 0.28 <= reach <= min(3.25, 0.70 * length * g)
                    and displacement <= 0.72
                    and abs((p[tip] - old[tip]) @ n) * g <= 0.30
                ):
                    target[tip] = p[tip]
            if np.array_equal(old, target):
                continue
            target = target.round(4)
            if safe_roof.covers(LineString(target)) and not seams.conflict(target, neighbours, g):
                extensions.append((int(j), target))
        if near:
            matches[i] = (near, extensions, not connected.any())
    return matches


def proposals(layer, raw, landed, scores, heights, g, policy, *, image, matches):
    """Score competing observations while keeping signed or disputed geometry protected."""
    rows = list(layer["lines"])
    protected = pending(layer)
    edits = []
    withdrawn = set()
    for i, (near, extensions, isolated) in matches.items():
        old = rows[i]
        if isolated and max(scores[near]) < policy.get("retain", 0):
            withdrawn.add(i)
            edits.append(dict(method="withdraw", before=old, after=None))
            continue
        for j, new in sorted(extensions, key=lambda pair: -scores[pair[0]]):
            if scores[j] < policy.get("complete", 1.01):
                break
            if seams.conflict(
                new,
                [
                    np.asarray(r["points"])
                    for idx, r in enumerate(rows)
                    if idx != i and idx not in withdrawn
                ],
                g,
            ):
                continue
            rows[i] = {**old, "points": new.tolist(), "positionSource": "weightedValleyExtension"}
            edits.append(dict(method="complete", before=old, after=rows[i]))
            break
    rows = [r for i, r in enumerate(rows) if i not in withdrawn]
    occupied = [np.asarray(r["points"]) for r in rows]
    accepted = 0
    for index in np.argsort(-scores, kind="stable"):
        confidence = float(scores[index])
        if confidence < min(policy["add"], policy["relabel"]) or accepted >= policy["limit"]:
            break
        p = landed[index]
        if policy.get("cornerCheck") and not (
            image[index, 8] >= 0.55 or (image[index, 5] >= 0.42 and image[index, 7] >= 0.45)
        ):
            continue
        if (
            policy.get("surveyCheck")
            and max(heights[index, 1], heights[index, len(SECTION) + 1]) < 0.09
        ):
            continue
        # Handle a genuinely coincident wrong type before checking for duplicates.
        conflicts = [i for i, q in enumerate(occupied) if direct.duplicate(p, q, g)]
        if conflicts:
            if confidence < policy["relabel"] or len(conflicts) != 1:
                continue
            i = conflicts[0]
            old = rows[i]
            if (
                old["kind"] not in ("hip", "ridge")
                or old.get("source") not in parent.spans.MACHINE
                or old["id"] in protected
                or not equivalent(raw[index], occupied[i], g)
            ):
                continue
            # Existing physically verified folds take priority over a photo-based relabel.
            if old.get("typeSource") or old.get("source") in (
                "heightCheckedRidge",
                "pointVerifiedCrest",
            ):
                continue
            rows[i] = {
                **old,
                "kind": "valley",
                "typeSource": "weightedValley",
                "typeScore": round(confidence, 6),
            }
            edits.append(dict(method="relabel", before=old, after=rows[i]))
            accepted += 1
        elif confidence >= policy["add"] and not seams.conflict(p, occupied, g):
            coords = np.round(p, 4)
            key = (
                "weighted-valley-" + hashlib.sha256(coords.astype("<f8").tobytes()).hexdigest()[:12]
            )
            if any(r["id"] == key for r in rows):
                continue
            row = dict(
                id=key,
                kind="valley",
                source="weightedValley",
                score=round(confidence, 6),
                points=coords.tolist(),
            )
            rows.append(row)
            occupied.append(coords)
            edits.append(dict(method="add", before=None, after=row))
            accepted += 1
    return {**layer, "lines": rows, "valleyWeightEdits": edits}


def refine(photo, roof, g, graph, card, weights, xyz=None):
    raw, landed, h, image = observations(photo, roof, g)
    heights = height_features(photo, roof, g, raw, xyz)
    scores = probabilities(h, image, heights, weights)
    result = {}
    for tier, layer in (("automatic", graph), ("review", graph["reviewCrests"])):
        policy = card["policies"]["survey" if xyz is not None and len(xyz) else "photo"][tier]
        result[tier] = proposals(
            layer,
            raw,
            landed,
            scores,
            heights,
            g,
            policy,
            image=image,
            matches=comparisons(layer, raw, landed, roof, g),
        )
    auto = result["automatic"]
    return {
        **auto,
        "status": "predicted" if auto["lines"] or auto.get("apexes") else graph.get("status"),
        "reviewCrests": result["review"],
    }


def apply(photo, roof, g, graph, xyz=None):
    card, w = release_weights(REGISTRATION)
    if graph["checkpointSha256"] != card["parent"]:
        raise ValueError("The edited valley weights require the registered v23 drawing")
    return {
        **refine(photo, roof, g, graph, card, w, xyz),
        "version": VERSION,
        "checkpointSha256": file_hash(REGISTRATION),
    }


def predict(photo, roof, g):
    v21 = parent.parent.parent.predict(photo, roof, g)
    v22 = parent.parent.apply(photo, roof, g, v21)
    return apply(photo, roof, g, parent.apply(photo, roof, g, v22, original=photo))

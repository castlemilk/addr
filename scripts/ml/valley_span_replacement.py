"""Replace a displaced automatic valley with one supported complete span without drawing a duplicate."""

import numpy as np

from . import roof_line_field as field


def alternatives(lines, candidates, g, *, limit=1):
    """Find competing placements of each physical valley; reject crossings with its neighbours."""
    pool = [q for q in candidates if q["kind"] == "valley" and "incumbent" not in q]
    if not pool:
        return []
    points = np.array([q["points"] for q in pool]) * g
    v = points[:, 1] - points[:, 0]
    lengths = np.linalg.norm(v, axis=1)
    scores = np.array([q["score"] for q in pool])
    options = []
    for index, old in enumerate(lines):
        if old["kind"] != "valley" or old.get("reviewOnly"):
            continue
        ref = np.asarray(old["points"]) * g
        axis = ref[1] - ref[0]
        size = np.linalg.norm(axis)
        if size < 1e-6:
            continue
        u = axis / size
        normal = np.array([-u[1], u[0]])
        difference = points - ref
        straight = np.linalg.norm(difference, axis=-1)
        reverse = np.linalg.norm(points - ref[::-1], axis=-1)
        gap = np.where((straight.max(1) <= reverse.max(1))[:, None], straight, reverse)
        error = gap.max(1)
        incumbent_score = scores[error <= 0.42].max(initial=0)
        along = (points - ref[0]) @ u
        shared = np.minimum(size, along.max(1)) - np.maximum(0, along.min(1))
        possible = (
            (np.abs(v @ u) >= lengths * np.cos(np.deg2rad(16)))
            & (shared > 0.50 * np.minimum(lengths, size))
            & (lengths >= 0.53 * size)
            & (lengths <= 1.95 * size)
        )
        possible &= (
            (gap.min(1) <= 1.15)
            & (error >= 0.43)
            & (error <= min(5.5, 0.65 * size + 0.55))
            & (abs((points.mean(1) - ref.mean(0)) @ normal) <= 0.9)
        )
        neighbours = lines[:index] + lines[index + 1 :]
        accepted = 0
        for j in np.argsort(-scores):
            if not possible[j] or scores[j] <= incumbent_score:
                continue
            item = pool[j]
            if field.select([item], {"valley": 0}, g, prior=neighbours):
                options.append(
                    dict(
                        index=index,
                        candidate=item,
                        margin=round(float(scores[j] - incumbent_score), 6),
                    )
                )
                accepted += 1
                if accepted >= limit:
                    break
    return sorted(options, key=lambda a: -a["candidate"]["score"])


def apply(lines, options, g, threshold, margin):
    output = list(lines)
    for o in options:
        i, c = o["index"], o["candidate"]
        if c["score"] < threshold or o["margin"] < margin:
            continue
        if not field.select([c], {"valley": 0}, g, prior=output[:i] + output[i + 1 :]):
            continue
        old = output[i]
        output[i] = {
            **old,
            "points": c["points"],
            "score": c["score"],
            "source": "junction-span-replacement",
            "previousPoints": old["points"],
        }
    return output


def paired_features(image, views, roof, g, lines, options, session):
    """Compare optical support for the current and suggested placements in each capture."""
    from . import pitch_junction_evidence as evidence
    from . import wing_valley_spans as wing

    if not options:
        return np.empty((0, 0), np.float32)
    old = np.array([lines[o["index"]]["points"] for o in options])
    new = np.array([o["candidate"]["points"] for o in options])
    xy = np.concatenate((old, new))
    a, b = np.split(wing.measure(image, roof, g, xy, session), 2)
    other = evidence.independent_view(image, views)
    c, d = (a, b) if other is None else np.split(wing.measure(other, roof, g, xy, session), 2)
    direct = np.linalg.norm(old - new, axis=2)
    reverse = np.linalg.norm(old - new[:, ::-1], axis=2)
    gaps = np.where((direct.max(1) <= reverse.max(1))[:, None], direct, reverse) * g
    metadata = np.array(
        [
            [
                o["candidate"]["score"],
                o["margin"],
                o["candidate"]["family"],
                float(other is not None),
            ]
            for o in options
        ]
    )
    return np.column_stack([metadata, gaps.min(1), gaps.max(1), a, b, b - a, d - c]).astype(
        np.float32
    )


def classify(options, x, head):
    from .small_roof_elbows import probabilities

    if not options:
        return []
    score = probabilities(x, head)
    output = []
    chosen = set()
    for i in np.argsort(-score):
        old = options[i]["index"]
        if old in chosen:
            continue
        chosen.add(old)
        output.append({**options[i], "changeScore": round(float(score[i]), 6)})
    return output


def approved(lines, ranked, g, threshold):
    chosen = [q for q in ranked if q["changeScore"] >= threshold]
    return apply(lines, chosen, g, 0, 0)

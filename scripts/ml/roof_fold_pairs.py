"""Find duplicate typed strokes using lateral separation over their shared extent."""

import numpy as np

from .roof_fold_evidence import KINDS, evaluate_head


def pairs(graph, g):
    lines = graph["lines"]
    out = []
    for i, q in enumerate(lines):
        if q.get("faceSpans"):
            continue
        p = np.array(q["points"]) * g
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        if length < 0.75:
            continue
        u = v / length
        n = u[::-1] * [-1, 1]
        for j, other in enumerate(lines[:i]):
            if other.get("faceSpans") or other["kind"] != q["kind"]:
                continue
            z = np.array(other["points"]) * g
            w = z[1] - z[0]
            second = np.linalg.norm(w)
            if second < 0.75:
                continue
            cos = abs(w @ u) / second
            if cos < 0.974:
                continue
            along = np.sort((z - p[0]) @ u)
            left = max(0.0, along[0])
            right = min(length, along[1])
            overlap = right - left
            if overlap / min(length, second) < 0.69:
                continue
            aa = (z[0] - p[0]) @ u
            across = ((z[0] - p[0]) @ n) + (np.array([left, right]) - aa) * (w @ n) / (w @ u)
            separation = max(abs(across))
            if separation > 0.56:
                continue
            out.append(
                (
                    i,
                    j,
                    [
                        separation,
                        abs(across.mean()),
                        cos,
                        overlap / min(length, second),
                        overlap / max(length, second),
                        length,
                        second,
                        abs(length - second),
                        *np.eye(3)[KINDS.index(q["kind"])],
                    ],
                )
            )
    return out


def inputs(obs, graph, fold):
    opts = pairs(graph, obs.g)
    if not opts:
        return []
    idx = sorted({q for i, j, _ in opts for q in (i, j)})
    p = np.array([graph["lines"][i]["points"] for i in idx])
    z = evaluate_head(obs.matrix(p), fold)
    values = {
        i: [float(v[KINDS.index(graph["lines"][i]["kind"])]), float(v[3])]
        for i, v in zip(idx, z, strict=True)
    }
    result = []
    for i, j, features in opts:
        for delete, other in ((i, j), (j, i)):
            length, sp = (features[5], features[6]) if delete == i else (features[6], features[5])
            feat = [
                *features[:5],
                length / sp,
                np.log1p(length),
                np.log1p(sp),
                *features[8:],
                *values[delete],
                *values[other],
                values[other][0] - values[delete][0],
                len(
                    set(graph["lines"][delete].get("faces", []))
                    & set(graph["lines"][other].get("faces", []))
                ),
            ]
            result.append((delete, other, feat))
    return result


def offers(obs, graph, fold, head):
    opts = inputs(obs, graph, fold)
    if not opts:
        return []
    prediction = evaluate_head(np.asarray([v for _, _, v in opts]), head).ravel()
    # Each kept counterpart must survive. This prevents dropping every member of a cluster.
    result = []
    protected = set()
    missing = set()
    for pos in np.argsort(-prediction, kind="stable"):
        i, j, _ = opts[pos]
        if i in missing or i in protected or j in missing:
            continue
        missing.add(i)
        protected.add(j)
        result.append(
            (
                "pair",
                float(prediction[pos]),
                1.0,
                {**graph["lines"][i], "pairedWith": graph["lines"][j]["id"]},
            )
        )
    return result

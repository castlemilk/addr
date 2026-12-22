"""Flag an existing roof line beside a newly recovered physical crest for joint review."""

import numpy as np

from . import roof_crest_sections as sections


def inspect(layer, xyz, g):
    new = [r for r in layer["lines"] if r.get("source") == "measuredSurfaceCrest"]
    prior = [
        r
        for r in layer["lines"]
        if r["kind"] == "ridge" and r.get("source") != "measuredSurfaceCrest"
    ]
    checks = []
    for a in new:
        p = np.asarray(a["points"]) * g
        u, length = sections.parent.unit(p)
        normal = sections.parent.normal(u)
        for b in prior:
            q = np.asarray(b["points"]) * g
            v, other = sections.parent.unit(q)
            t = np.sort((q - p[0]) @ u)
            d = (q - p[0]) @ normal
            if abs(u @ v) < 0.965 or d.prod() < 0 or max(abs(d)) > 2.5:
                continue
            start, end = max(0.0, t[0]), min(length, t[1])
            if end - start < 0.50 * min(length, other):
                continue
            before, after = sections.check(xyz, q), sections.check(xyz, p)
            if before["reason"] != "single_plane" or after["reason"] is not None:
                continue
            neighbours = [
                r["id"]
                for r in layer["lines"]
                if r["id"] != b["id"]
                and np.min(np.linalg.norm(q[:, None] - np.asarray(r["points"]) * g, axis=2)) < 0.35
            ]
            mid = p[0] + u * ((start + end) / 2)
            on_prior = q[0] + v * ((mid - q[0]) @ v)
            checks.append(
                dict(
                    lines=[b["id"], a["id"]],
                    kinds=["ridge", "ridge"],
                    point=((mid + on_prior) / (2 * g)).round(4).tolist(),
                    gapM=round(float(np.mean(abs(d))), 3),
                    overlapM=round(float(end - start), 3),
                    reason="prior_line_on_adjacent_plane",
                    attachedLines=neighbours,
                    priorEvidence=before,
                    newEvidence=after,
                )
            )
    return checks


def apply(graph, xyz, g):
    def tag(layer):
        if xyz is None or len(xyz) < 50:
            return layer
        existing = {frozenset(p["lines"]): p for p in layer.get("parallelChecks", [])}
        for check in inspect(layer, xyz, g):
            pair = frozenset(check["lines"])
            existing[pair] = {**existing.get(pair, {}), **check}
        return {**layer, "parallelChecks": list(existing.values())}

    return {
        **tag(graph),
        "reviewCrests": tag(graph["reviewCrests"]),
        "surfaceParallelReviewSha256": sections.parent.base.parent.weighted.file_hash(__file__),
    }

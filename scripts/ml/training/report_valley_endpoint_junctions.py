"""Locate gained and lost survey branches on the exact aerial used by both drawings."""

from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, box

from ..scene_training import atomic_json
from . import confirm_valley_endpoint_junctions as test
from . import report_valley_endpoint_drawing as visual
from .prepare_parallel_folds import saved


def errors(ref, points, g):
    a, b = np.array(ref), np.array(points)
    distances = min((np.linalg.norm(a - p, axis=1) * g for p in (b, b[::-1])), key=max)
    return sorted(distances.round(3).tolist())


def inspect():
    before, after = test.BEFORE, test.AFTER
    scored = saved(test.OUT / "per-roof.json.gz")
    panels = defaultdict(dict)
    local = []
    for r in scored:
        if r["panel"] == "human":
            local.append(
                dict(
                    roof=r["id"],
                    name=visual.NAMES[r["id"]],
                    missed=r[after]["valley"]["missed"],
                    missedWithRankedLine=r["missedWithProposedRoute"],
                )
            )
            continue
        hits, current = (set(r[v]["matches"]) for v in (before, after))
        if current != hits:
            panels[r["panel"], r["tile"]][r["id"]] = r
    cases = []
    figures = []
    for (area, tile), items in panels.items():
        folder, manifest = (
            (test.DATA, test.MANIFEST) if area == "east" else test.previous.source.files(area)[:2]
        )
        labels = test.previous.old.prior.data.labels
        for uid, im, _roof, g, shift, tri in labels.crests.registered_roofs(
            folder, tile, test.read(manifest)["tiles"][tile]
        ):
            if uid not in items:
                continue
            r = items[uid]
            frozen = (
                test.east_drawings()[uid] if area == "east" else test.previous.draws()[area, uid]
            )
            ref = labels.swiss_lines(tri, g, shift)["valley"]
            graphs = [frozen[before], frozen[before if r["check"] else test.FIRST]]
            lines = [visual.valley_rows(z) for z in graphs]
            matches = [dict(test.previous.old.compare("valley", ref, v, g)) for v in lines]
            delta = r[after]["valley"]["coveredM"] - r[before]["valley"]["coveredM"]
            faces = r[after]["faces"]["matched"] - r[before]["faces"]["matched"]
            for i in sorted(matches[0].keys() ^ matches[1].keys()):
                gained = i in matches[1]
                prior = r["removed"] if gained else [lines[0][matches[0][i]]]
                update = [lines[1][matches[1][i]]] if gained else r["added"]
                record = dict(
                    area=area,
                    tile=tile,
                    roof=uid,
                    branch=i,
                    result="recovered" if gained else "lost",
                    input=frozen["input"],
                    surveyedLengthM=round(LineString(ref[i]).length * g, 3),
                    beforeEndpointsM=[errors(ref[i], q["points"], g) for q in prior],
                    afterEndpointsM=[errors(ref[i], q["points"], g) for q in update],
                    replacedPreviouslyDrawnValley=bool(r["removed"]),
                    roofCoveredLengthDeltaM=round(delta, 4),
                    roofCorrectFaceDelta=faces,
                )
                cases.append(record)
                figures.append((delta, record["result"], im, g, graphs, ref[i], faces))
    atomic_json(test.OUT / "endpoint-audit.json", dict(survey=cases, Mooroolbark=local))
    examples = [
        max((f for f in figures if f[1] == "recovered"), key=lambda x: x[0]),
        min((f for f in figures if f[1] == "lost"), key=lambda x: x[0]),
    ]
    views = []
    for delta, action, im, g, graphs, marked, face_delta in examples:
        crop = box(*LineString(marked).buffer(6 / g).bounds)
        title = f"Marked valley {action}   ·   roof coverage {delta:+.1f} m   ·   correct faces {face_delta:+d}"
        views.append((title, im, crop, dict(zip(test.previous.V, graphs, strict=True)), [marked]))
    visual.render(
        views,
        (test.OUT / "survey-gain-and-loss.jpg").resolve(),
        versions=("v33.2 valleys", "v34.2 valleys"),
    )


if __name__ == "__main__":
    inspect()

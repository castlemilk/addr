"""Introduce an interior face boundary on survey-matched valleys, then add a real three-way junction."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split

from .. import roof_continuous_valleys as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import evaluate_continuous_valleys as trial
from .prepare_parallel_folds import compressed, saved


def split_face(graph, target, g):
    """Return two adjacent valley pieces and the new, unclassified boundary of their face."""
    p = np.asarray(target["points"])
    d = p[1] - p[0]
    if np.linalg.norm(d) * g < 1.5:
        return None
    mid = p.mean(0)
    normal = d[::-1] * [-1, 1] / np.linalg.norm(d)
    for face in graph["roofFaces"]:
        uid = face["id"]
        if uid not in target["faces"]:
            continue
        shape = Polygon(face["ring"], face["holes"])
        diag = np.linalg.norm(np.subtract(shape.bounds[2:], shape.bounds[:2])) + 2 / g
        cut = LineString([mid - diag * normal, mid + diag * normal])
        pieces = list(split(shape, cut).geoms)
        if len(pieces) != 2 or min(s.area for s in pieces) * g**2 < 0.5:
            continue
        common = pieces[0].boundary.intersection(pieces[1].boundary)
        options = [
            q
            for q in getattr(common, "geoms", [common])
            if q.geom_type == "LineString"
            and q.distance(Point(mid)) * g < 0.014
            and q.length * g > 0.6
        ]
        if not options:
            continue
        ends = np.array(max(options, key=lambda q: q.length).coords)[[0, -1]]
        end = ends[np.linalg.norm(ends - mid, axis=1).argmax()]
        if min(np.linalg.norm(ends - mid, axis=1)) * g > 0.025:
            continue
        ids = [uid + "-split-control-" + str(i) for i in range(2)]
        borders = [f.boundary.buffer(0.025 / g) for f in pieces]
        rows = []
        for q in graph["lines"]:
            if uid not in q["faces"]:
                rows.append(q)
                continue
            clipped = (
                [q]
                if q["id"] != target["id"]
                else [
                    {**q, "id": q["id"] + suffix, "points": np.array(pair).tolist()}
                    for suffix, pair in (("-inner", [p[0], mid]), ("-outer", [mid, p[1]]))
                ]
            )
            for edge in clipped:
                seg = LineString(edge["points"])
                owners = [
                    i
                    for i, b in enumerate(borders)
                    if seg.intersection(b).length > 0.99 * seg.length
                ]
                if len(owners) != 1:
                    break
                rows.append(
                    {
                        **edge,
                        "faces": [
                            ids[owners[0]] if name == uid else name for name in edge["faces"]
                        ],
                    }
                )
            else:
                continue
            break
        else:
            new_faces = [q for q in graph["roofFaces"] if q["id"] != uid] + [
                dict(
                    id=name,
                    ring=list(s.exterior.coords)[:-1],
                    holes=[list(h.coords)[:-1] for h in s.interiors],
                    areaM2=s.area * g**2,
                )
                for name, s in zip(ids, pieces, strict=True)
            ]
            stem = dict(
                id="split-control-ridge",
                kind="ridge",
                faces=ids,
                points=[mid.tolist(), end.tolist()],
            )
            return {**graph, "lines": rows, "roofFaces": new_faces}, stem
    return None


def check(job):
    a, t = job
    rows = {r["id"]: r for r in saved(trial.WORK / f"control-{a}-{t}.json.gz")}
    results = []
    with trial.roster.area(a) as key:
        for uid, _, roof, g, ref, _, _ in trial.old.first.old.first.references(key, t):
            if uid not in rows:
                continue
            graph = rows[uid][trial.old.NEW]
            valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
            marked = [(np.asarray(p) * g).tolist() for p in ref["valley"]]
            prediction = [(np.asarray(q["points"]) * g).tolist() for q in valleys]
            for reference, i in line_match_pairs(marked, prediction):
                q = valleys[i]
                case = dict(roof=uid, panel=a, reference=reference, line=q["id"])
                split_case = split_face(graph, q, g)
                if split_case is None:
                    results.append({**case, "status": "ineligible"})
                    continue
                divided, stem = split_case
                pieces = {q["id"] + "-inner", q["id"] + "-outer"}
                new = model.revise(None, roof, g, divided)
                traced = [
                    s
                    for s in new["lines"]
                    if pieces <= {edge["id"] for edge in s.get("faceSpans", [])}
                ]
                whole = bool(
                    len(traced) == 1
                    and LineString(q["points"])
                    .intersection(LineString(traced[0]["points"]).buffer(0.025 / g))
                    .length
                    >= 0.99 * LineString(q["points"]).length
                )
                tee = {**divided, "lines": [*divided["lines"], stem]}
                with_ridge = model.revise(None, roof, g, tee)
                blocked = not any(
                    pieces <= {edge["id"] for edge in s.get("faceSpans", [])}
                    for s in with_ridge["lines"]
                )
                results.append(
                    {
                        **case,
                        "status": "tested",
                        "assembled": len(traced) == 1,
                        "rejoined": whole,
                        "stoppedAtRidge": blocked,
                    }
                )
    return results


def report():
    scores = {r["id"]: r for r in saved(trial.OUT / "scores.json.gz")}
    groups = defaultdict(list)
    for r in saved(trial.OUT / "drawings.json.gz"):
        if scores[r["id"]][trial.old.NEW]["matches"]:
            groups[r["panel"], r["tile"]].append(r)
    for (a, t), rows in groups.items():
        compressed(trial.WORK / f"control-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(5, initializer=trial.roster.previous.earlier.init) as pool:
        results = [r for batch in pool.map(check, groups) for r in batch]
    atomic_json(
        trial.OUT / "controlled-splits.json",
        dict(checkpoint=model.DIGEST(model.CARD), cases=results),
    )
    tested = [r for r in results if r["status"] == "tested"]
    print(
        "Eligible",
        len(tested),
        "of",
        len(results),
        "matched lines; recovered",
        sum(r["rejoined"] for r in tested),
        "stopped at ridge",
        sum(r["stoppedAtRidge"] for r in tested),
    )


if __name__ == "__main__":
    report()

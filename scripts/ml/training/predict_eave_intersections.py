"""Inference and cross-record conflict checks. Scoring has no write path into this module."""

import sys
from pathlib import Path

from shapely import Polygon
from shapely.affinity import translate

from . import rank_eave_intersections as ranking
from . import samples_eave_intersections as s
from . import train_eave_intersections as fit
from .reserve_eave_intersections import OUT, PLAN, SPLIT, WORK, digest, prev, read, seal, verify

sys.setrecursionlimit(max(sys.getrecursionlimit(), 4096))
LOCK = OUT / "predictions-lock.json"
PRED = WORK / "predictions.json"
HERE = Path(__file__).parent


def adjacent(row, peers, blocks):
    key = row["id"]
    x, y, *_ = blocks[key]["bounds"]
    p = Polygon(*row["start"])
    for k, q in peers.items():
        if k == key:
            continue
        dx, dy, *_ = blocks[k]["bounds"]
        if max(abs(dx - x), abs(dy - y)) * row["g"] > 350:
            continue
        other = translate(q, dx - x, dy - y)
        if other.distance(p) * row["g"] < 22 and p.intersection(other).area < 0.03 * min(
            p.area, q.area
        ):
            yield k, dx - x, dy - y, other


def concurrent(answers):
    rejected = set()
    growth = {}
    for k, e in answers.items():
        if e["picks"]["after"] is not None:
            growth[k] = Polygon(*e["drawings"]["after"]) - Polygon(*e["drawings"]["before"])
    for k, a in growth.items():
        for other, x, y in answers[k]["peers"]:
            if (
                other in growth
                and a.distance(translate(growth[other], x, y)) * answers[k]["g"] < 0.2
            ):
                rejected.update([k, other])
    for k in rejected:
        a = answers[k]
        a["why"][a["picks"]["after"]]["reason"] = "competing changes"
        a["picks"]["after"] = None
        a["drawings"]["after"] = a["drawings"]["before"]


def apply(rows, models, rule, blocks, synthetic=False):
    scores = fit.predict(rows, models)
    answers = {}
    worlds = {r["id"]: Polygon(*r["start"]) for r in rows} if not synthetic else {}
    for r, v in zip(rows, scores, strict=True):
        near = list(adjacent(r, worlds, blocks))
        picks, why = ranking.select(r, v, rule, [q for k, x, y, q in near])
        out = {"before": r["start"]}
        for n, j in picks.items():
            out[n] = r["opts"][j]["shape"] if j is not None else out["before"]
        answers[r["key"]] = dict(
            id=r["id"],
            picks=picks,
            why=why,
            drawings=out,
            g=r["g"],
            peers=[(k, dx, dy) for k, dx, dy, _ in near],
            scope=r.get("scope"),
            mode=r.get("mode"),
            role=r["role"],
        )
    concurrent(answers)
    return answers


def signatures():
    files = [
        PRED,
        PLAN,
        SPLIT,
        fit.FIT,
        fit.MODEL,
        ranking.__file__,
        s.TEST,
        s.HOLD,
        s.__file__,
        s.geom.__file__,
        __file__,
        HERE / "judge_eave_intersections.py",
        HERE / "judge_level_contours.py",
        HERE / "judge_whole_eaves.py",
        HERE / "score_eave_routing.py",
        prev.OUT / "alignment-limits.json",
        prev.BASE / "check-levels.json",
        prev.WORK / "review.json",
        prev.PREVIOUS / "items.json",
        prev.OUT / "decision.json",
    ]
    for w in read(s.windows.WINDOWS) + read(s.fresh.EXT):
        files.extend([w["mask"], w["photo"]])
    return {str(f): digest(f) for f in sorted(set(Path(f) for f in files))}


def main():
    verify()
    net, rule = fit.load()
    blocks = read(SPLIT)["rows"]
    out = {}
    for name, f in [("archive", s.HOLD), ("artificial", s.TEST)]:
        inputs = read(f)
        for k, v in inputs["files"].items():
            if digest(k) != v:
                raise ValueError(k)
        rows = inputs["rows"]
        if any(
            r["sha"] != blocks[r["id"]]["sha"]
            or blocks[r["id"]]["role"] in ("train", "calibration")
            for r in rows
        ):
            raise ValueError("Role mismatch")
        out[name] = apply(rows, net, rule, blocks, name == "artificial")
        if len(out[name]) != len(rows):
            raise ValueError("Duplicate")
    seal(PRED, out)
    seal(LOCK, dict(files=signatures(), active=False, rule=rule))
    print(digest(PRED), digest(LOCK))


if __name__ == "__main__":
    main()

"""Score the third trial, including every failed projection and the unmodified twin."""

from collections import defaultdict

from shapely import Polygon

from . import judge_whole_eaves as judge
from . import rays_whole_eaves as run
from .collect_eave_shadow_join import digest, old, read, save
from .reserve_whole_eaves import OUT, WORK

DETAIL = WORK / "rays-scores.json"
REPORT = OUT / "rays.json"


def main():
    if read(run.LOCK)["files"] != run.signature():
        raise ValueError("Unlocked")
    rows = read(run.DATA)
    index = read(run.PLAN)["indices"]
    roster = old.source("holdout")
    scores = defaultdict(list)
    for i, r in enumerate(rows["survey"]):
        x = run.prev.first.clean(roster[index[i // 2]])
        if x["id"] != r["code"] or x["image"] != r["photo"]:
            raise ValueError("Survey mismatch")
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        u = judge.score(r, y)
        scores[r["kind"]].append(u)
        if r["contact"] and r["kind"] == "touch":
            scores["long"].append(u)
    marks = {z["code"]: z for z in read(judge.DETAIL)["photo"]}
    for r in rows["local"]:
        if r["code"] in marks:
            s = marks[r["code"]]
            u = judge.score(r, run.prev.first.poly(s["truth"]), s["number"])
            scores["photo"].append(u)
    save(DETAIL, dict(scores))
    summary = {k: judge.metrics(v) for k, v in scores.items()}
    save(REPORT, dict(lock=digest(run.LOCK), scores=digest(DETAIL), metrics=summary))
    for k, group in summary.items():
        print(
            k,
            [
                (mode, m["n"], m["misses"], m["falseAdd"], m["changed"], m["iou"], m["missing"])
                for mode, m in group.items()
            ],
        )


if __name__ == "__main__":
    main()

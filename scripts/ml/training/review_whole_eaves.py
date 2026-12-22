"""Assess context-only drafts without treating blank margins in an old edit as negatives."""

from collections import defaultdict

from shapely import Polygon

from . import extent_whole_eaves as run
from . import judge_whole_eaves as judge
from .collect_eave_shadow_join import digest, old, read, save
from .reserve_whole_eaves import OUT, WORK

DETAIL = WORK / "extent-scores.json"
REPORT = OUT / "extent.json"


def main():
    if (
        read(run.LOCK)["files"] != run.signature()
        or digest(judge.DETAIL) != read(judge.REPORT)["details"]
    ):
        raise ValueError("Unlocked")
    rows = read(run.PRED)
    answers = read(judge.DETAIL)
    blind = {r["code"]: r for r in answers["photo"]}
    scores = defaultdict(list)
    local = {r["code"]: r for k in ["edited", "accepted"] for r in answers[k]}
    source = old.source("holdout")
    indices = read(run.PLAN)["indices"]
    for i, r in enumerate(rows["stress"]):
        raw = run.first.clean(source[indices[i // 2]])
        if raw["id"] != r["code"] or raw["image"] != r["photo"]:
            raise ValueError("Survey mismatch")
        y = Polygon(raw["eave"]["ring"], raw["eave"]["holes"])
        s = judge.score(r, y)
        scores[r["kind"]].append(s)
        if r["kind"] == "touch" and r["contact"]:
            scores["contact"].append(s)
    for r in rows["local"]:
        k = r["code"]
        if k in blind:
            ref = blind[k]
            scored = judge.score(r, run.first.poly(ref["truth"]), ref["number"])
            scores["photo"].append(scored)
            if r["contact"]:
                scores["truncated"].append(scored)
        if (
            r["shapes"]["before"]
            != next(u for u in read_cached() if u["code"] == k)["shapes"]["before"]
        ):
            raise ValueError("Input changed")
        if k not in local:
            raise ValueError(k)
    save(DETAIL, dict(scores))
    data = {k: judge.metrics(z) for k, z in scores.items()}
    for k, v in data.items():
        print(
            k,
            [
                (mode, m["n"], m["misses"], m["falseAdd"], m["changed"], m["iou"], m["missing"])
                for mode, m in v.items()
            ],
        )
    save(REPORT, dict(lock=digest(run.LOCK), scores=digest(DETAIL), metrics=data))


def read_cached():
    if not hasattr(read_cached, "rows"):
        read_cached.rows = read(run.first.PRED)["local"]
    return read_cached.rows


if __name__ == "__main__":
    main()

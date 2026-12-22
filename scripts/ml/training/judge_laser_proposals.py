"""Exploratory follow-up on the scored rooftops, restricted to proposal recall."""

import numpy as np
from shapely import Polygon, from_wkt

from .collect_oblique_eaves import previous
from .judge_return_drawings import inputs, targets
from .laser_proposal_data import laser
from .reserve_oblique_roofs import WORK, include_wave
from .train_laser_proposals import CACHE, NAME, OUT, bank, digest, hits, read, write


def main():
    sealed = read(OUT / "laser-run.json")
    for k, path in dict(
        model=OUT / "laser-model.json",
        predictions=CACHE / "laser-scores.json",
        candidates=CACHE / (NAME + "-laser.json"),
        reserve=OUT / "reserve.json",
    ).items():
        if sealed[k] != digest(path):
            raise ValueError("Different proposal run")
    seeds, old = previous(NAME)
    scores = read(CACHE / "laser-scores.json")
    test = bank(NAME)
    records = [r for t, *_ in inputs(OUT) for r in test[t]]
    prior = read(CACHE / (NAME + "-scores.json"))
    details = read(WORK / (NAME + "-endpoints.json"))
    results = []
    for i, (seed, r, prev, y, (truth, near), before) in enumerate(
        zip(seeds, records, prior, scores, targets(NAME), old, strict=True)
    ):
        if not seed["uid"] == r["uid"] == truth["uid"] == prev["uid"]:
            raise ValueError("Different order")
        p = from_wkt(seed["p"])
        ranking = np.argsort(-np.array(y), kind="stable")
        match = hits(r, truth, seed) >= 0.65 if len(y) else []
        valid = [j for j in ranking if laser.safe(p, r["bank"][j], seed["g"], near)]
        rank = next((n for n, j in enumerate(ranking, 1) if match[j]), None)
        sRank = next((n for n, j in enumerate(valid, 1) if match[j]), None)
        draft = before.get("draft")
        extra = {}
        if draft and not before["pick"]:
            q = Polygon(draft["part"])
            dist = min((p.distance(o) * seed["g"] for o in near), default=1000.0)
            clear = min((q.distance(o) * seed["g"] for o in near), default=1000.0)
            info = details.get(str(i), {})
            extra = dict(
                houseM=dist,
                draftM=clear,
                supported=bool(info.get("closed") and not info["dark"]),
                matches=prev.get("audit", {}).get("held", False),
            )
        results.append(
            dict(
                id=prev["id"],
                index=i,
                kind=prev["kind"],
                reason=prev.get("reason"),
                original=bool(prev.get("audit", {}).get("matched")),
                n=len(y),
                rank=rank,
                safeRank=sRank,
                top=float(max(y)) if len(y) else None,
                topSafe=float(y[valid[0]]) if valid else None,
                topRing=r["bank"][ranking[0]]["ring"] if len(y) else None,
                topSafeRing=r["bank"][valid[0]]["ring"] if valid else None,
                **extra,
            )
        )
    sections = [r for r in results if r["kind"] == "level"]
    missing = [r for r in sections if r["reason"] == "no matching proposal"]
    report = dict(
        reviewOnly=True,
        eligible=len(sections),
        before=sum(r["original"] for r in sections),
        combined=sum(r["original"] or bool(r["rank"]) for r in sections),
        rank1=sum(r["rank"] == 1 for r in sections),
        possible=sum(bool(r["rank"]) for r in sections),
    )
    for field in ["rank", "safeRank"]:
        report[field] = {
            str(k): sum(0 < (r[field] or 0) <= k for r in missing) for k in [1, 3, 5, 999]
        }
    # A diagnostic score of 0.50 never grants permission to attach.
    for score, rank in [("top", "rank"), ("topSafe", "safeRank")]:
        test = [r for r in results if (r[score] or 0) >= 0.50]
        report[score] = dict(
            proposed=len(test),
            matched=sum(r[rank] == 1 for r in test),
            intact=sum(r["kind"] == "intact" for r in test),
        )
    side = [r for r in results if r.get("houseM", 1000.0) <= 1.25 < r.get("draftM", 0)]
    report["otherWall"] = {
        k: dict(n=len(group), matches=sum(r["matches"] for r in group))
        for k, group in [("all", side), ("supported", [r for r in side if r["supported"]])]
    }
    write(OUT / "laser-audit.json", dict(report=report, examples=results))
    print(report)


if __name__ == "__main__":
    with include_wave():
        main()

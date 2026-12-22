"""After forecast lock only, explain the archived misses. These labels never enter inference."""

from collections import Counter
from pathlib import Path

from shapely import Polygon, union_all
from shapely.geometry import shape

from . import isolate_eave_ownership as final
from .reserve_eave_ownership import OUT, WORK, bank, digest, read, save
from .score_eave_routing import LIMIT, grade


def main():
    if final.signature() != read(final.LOCK):
        raise ValueError("Stale")
    report = read(final.RESULT)
    detail = WORK / "isolated-scores.json"
    if digest(detail) != report["details"]:
        raise ValueError("Stale scores")
    all_rows = read(detail)
    scores = {r["code"]: r["values"]["trial"] for r in all_rows["replica_archived"]}
    contexts = read(final.last.CONTEXT)
    check = final.check
    check.run.init()
    counts = Counter()
    per_case = []
    for row in final.last.data():
        source = row["input"]
        uid = source["id"]
        key = uid + "-archived"
        if key not in scores:
            continue
        ref = row["reference"]
        counts[ref["policy"] + " total"] += 1
        if scores[key]["maxM"] <= LIMIT:
            continue
        t, low, rgb, g, seed = bank.survey(row)
        p = Polygon(source["eave"]["ring"])
        mark = grade(p, p, t, g)
        if any(scores[key][n] != v for n, v in mark.items()):
            raise ValueError("Trial moved, audit actual drawings")
        peers = check.run.maps.shapes(contexts[uid])
        trial = check.run.forecast(key, p, rgb, g, peers, None, diagnostics=True)
        if "trial" in final.isolate(check.restrict(trial))["actions"]:
            raise ValueError("Prediction changed")
        options = [grade(p, Polygon(q), t, g) for q in trial["options"]]
        level = 0 if low is None else p.difference(t).intersection(low).area * g * g
        union = union_all([shape(a["outline"]).buffer(0) for a in ref["levels"]])
        gap = p.hausdorff_distance(union) * g
        stop = [i for i, v in enumerate(options) if v["maxM"] <= LIMIT]
        policy = ref["policy"]
        counts[policy + " miss"] += 1
        counts["inside full projection tolerance"] += int(gap <= LIMIT)
        counts["full pass option"] += bool(stop)
        counts["best can pass"] += trial["trace"].get("best") in stop
        counts["more excess than missing"] += mark["extra"] > mark["missing"]
        counts["excess mostly on lower surface"] += level > max(0.01, mark["extra"] * 0.65)
        counts["substantial omission"] += mark["substantial"]
        counts["no option"] += not options
        counts["at least one closer"] += any(v["maxM"] < mark["maxM"] for v in options)
        per_case.append(
            dict(
                id=uid,
                tile=source["tile"],
                policy=policy,
                top=mark,
                fullGap=round(gap, 4),
                onLowerM2=round(level, 3),
                n=len(options),
                passOptions=stop,
                reason=trial["reason"],
                best=trial["trace"].get("best"),
            )
        )
    if len(per_case) != report["metrics"]["replica_archived"]["metrics"]["trial"]["misses"]:
        raise ValueError("Omission")
    save(
        OUT / "diagnosis.json",
        dict(
            source=digest(final.RESULT),
            code=digest(Path(__file__)),
            counts=dict(counts),
            rows=per_case,
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()

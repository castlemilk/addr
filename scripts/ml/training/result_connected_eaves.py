"""Run the same fixed judge on final connected spans. Keep the stress trials separate."""

from pathlib import Path

from . import assess_connected_eaves as earlier
from . import finish_connected_eaves as run
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

score = earlier.score
REPORT = OUT / "final.json"
DETAIL = WORK / "delivered.json"


def build():
    check()
    if (
        run.signature() != read(run.LOCK)
        or digest(earlier.DETAIL) != read(earlier.REPORT)["files"][str(earlier.DETAIL)]
    ):
        raise ValueError("Wrong run")
    saved = read(earlier.DETAIL)
    reference = {r["code"]: (k, r) for k in ("edited", "accepted") for r in saved[k]}
    count = {k: 0 for k in saved}
    for job in score.jobs(run.merge(), reference):
        k, r, y, num, group = job
        j = count[k]
        count[k] += 1
        previous = saved[k][j]
        if any(previous[t] != r[t] for t in ("code", "kind")) or group != previous["group"]:
            raise ValueError("Order")
        if group == "local" or r["shapes"]["after"] != r["shapes"]["initialCorner"]:
            current = score.evaluate(job)[1]
            if current["values"]["before"] != previous["values"]["before"]:
                raise ValueError("Baseline change")
            saved[k][j] = current
    if count != {k: len(v) for k, v in saved.items()}:
        raise ValueError("Incomplete")
    return saved


def stress():
    groups = {"arc": [], "clipped": []}
    jobs = (item for group in ("unseen", "confirmation") for item in run.stress.cases(group))
    bad = []
    for r, (x, y) in zip(read(run.PRED)["extra"], jobs, strict=True):
        if any(x[k] != r[k] for k in ("kind", "group", "photo", "code")) or not run.source.poly(
            r["shapes"]["before"]
        ).equals(x["input"]):
            raise ValueError("Wrong synthetic input")
        entry = score.grade.score(r, y)
        groups[r["kind"]].append(entry)
        q = entry["values"]["after"]
        if q["falseAdd"] or q["falseCut"] or q["iou"] < entry["values"]["before"]["iou"]:
            bad.append(
                dict(group=r["group"], kind=r["kind"], code=r["code"], values=entry["values"])
            )
    return dict(summary={k: score.grade.metrics(v) for k, v in groups.items()}, failures=bad)


def report(rows):
    out = earlier.report(rows)
    out["stress"] = stress()
    out["files"].update(
        {str(f): digest(f) for f in [Path(__file__), earlier.REPORT, run.LOCK, DETAIL]}
    )
    return out


if __name__ == "__main__":
    rows = build()
    save(DETAIL, rows)
    result = report(rows)
    save(REPORT, result)
    print(result["metrics"]["edited"]["after"])
    for name, pack in result["stress"]["summary"].items():
        print(name, pack["after"])

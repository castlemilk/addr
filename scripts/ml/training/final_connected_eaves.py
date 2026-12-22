"""Audit the last local change without touching either archived trial."""

from pathlib import Path

from . import endpoint_connected_eaves as run
from . import result_connected_eaves as full
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

REPORT = OUT / "endpoint.json"
DETAIL = WORK / "endpoint-scores.json"
score = full.score


def build():
    check()
    if (
        read(run.LOCK) != run.signature()
        or digest(full.DETAIL) != read(full.REPORT)["files"][str(full.DETAIL)]
    ):
        raise ValueError("Trial changed")
    saved = read(full.DETAIL)
    history = {r["code"]: (k, r) for k in ("edited", "accepted") for r in saved[k]}
    keys = {
        (x["group"], x["code"], x["kind"])
        for file in (run.PRED, run.previous.PRED)
        for x in read(file)["updates"]
    }
    seen = {k: 0 for k in saved}
    for job in score.jobs(run.merge(), history):
        k, r, y, num, group = job
        j = seen[k]
        seen[k] += 1
        old = saved[k][j]
        if old["code"] != r["code"] or old["kind"] != r["kind"]:
            raise ValueError("Pair")
        if group == "local" or (group, r["code"], r["kind"]) in keys:
            current = score.evaluate(job)[1]
            if current["values"]["before"] != old["values"]["before"]:
                raise ValueError("Baseline")
            saved[k][j] = current
    if seen != {k: len(v) for k, v in saved.items()}:
        raise ValueError("Dropped rows")
    return saved


def report(rows):
    out = full.earlier.report(rows)
    tests = read(run.PRED)["extra"]
    initial = read(run.stress.PRED)
    if tests == initial:
        out["stress"] = read(run.stress.REPORT)
    else:
        groups = {"arc": [], "clipped": []}
        jobs = (item for group in ("unseen", "confirmation") for item in run.stress.cases(group))
        for row, (x, y) in zip(tests, jobs, strict=True):
            if row["code"] != x["code"] or not run.source.poly(row["shapes"]["before"]).equals(
                x["input"]
            ):
                raise ValueError("Wrong test")
            groups[x["kind"]].append(score.grade.score(row, y))
        out["stress"] = {k: score.grade.metrics(v) for k, v in groups.items()}
    out["files"].update(
        {
            str(f): digest(f)
            for f in [Path(__file__), run.LOCK, run.stress.REPORT, full.REPORT, DETAIL]
        }
    )
    return out


if __name__ == "__main__":
    rows = build()
    save(DETAIL, rows)
    out = report(rows)
    save(REPORT, out)
    print(out["metrics"]["edited"]["after"])
    for name, t in out["stress"].items():
        print(name, t["after"])

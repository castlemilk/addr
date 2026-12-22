"""Recompute the changed rows and use the verified previous score for every identical row."""

from pathlib import Path

from . import measure_connected_eaves as second
from . import reconcile_connected_eaves as run
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

score = second.score
REPORT = OUT / "verified.json"
DETAIL = WORK / "assessed.json"


def result():
    check()
    if (
        run.signature() != read(run.LOCK)
        or digest(second.DETAIL) != read(second.REPORT)["files"][str(second.DETAIL)]
    ):
        raise ValueError("Drift")
    found = read(second.DETAIL)
    previous = {r["code"]: (k, r) for k in ("edited", "accepted") for r in found[k]}
    candidates = run.merge()
    seen = {k: 0 for k in found}
    for job in score.jobs(candidates, previous):
        k, a, y, number, group = job
        j = seen[k]
        row = found[k][j]
        if (row["code"], row["group"], row["kind"]) != (a["code"], group, a["kind"]):
            raise ValueError("Pairing")
        if group == "local" or a["shapes"]["partial"] != a["shapes"]["after"]:
            new = score.evaluate(job)[1]
            if new["values"]["before"] != row["values"]["before"]:
                raise ValueError("Baseline")
            found[k][j] = new
        seen[k] += 1
    if seen != {k: len(v) for k, v in found.items()}:
        raise ValueError("Missing outcomes")
    return found


def report(rows):
    out = second.report(rows)
    out["files"].update(
        {str(f): digest(f) for f in [Path(__file__), second.REPORT, run.LOCK, DETAIL]}
    )
    return out


if __name__ == "__main__":
    rows = result()
    save(DETAIL, rows)
    out = report(rows)
    save(REPORT, out)
    for k, v in out["metrics"].items():
        print(k, v["after"])

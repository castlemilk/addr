"""Second pass, using the same measure and physical groups as the first pass."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import judge_connected_eaves as score
from . import protect_connected_eaves as run
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

REPORT = OUT / "result.json"
DETAIL = WORK / "final.json"


def result():
    check()
    if (
        run.signature() != read(run.LOCK)
        or digest(score.DETAIL) != read(score.REPORT)["files"][str(score.DETAIL)]
    ):
        raise ValueError("Changed evidence")
    history = read(score.DETAIL)
    old = {r["code"]: (k, r) for k in ("edited", "accepted") for r in history[k]}
    jobs = list(score.jobs(run.merge(), old))
    output = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        for k, r in pool.map(score.evaluate, jobs, chunksize=40):
            prior = history[k][len(output[k])]
            if (
                any(r[t] != prior[t] for t in ["code", "kind", "group"])
                or prior["values"]["before"] != r["values"]["before"]
            ):
                raise ValueError("Mispair")
            output[k].append(r)
    if {k: len(v) for k, v in history.items()} != {k: len(v) for k, v in output.items()}:
        raise ValueError("Counts differ")
    return dict(output)


def report(results):
    out = score.report(results)
    out["files"].update(
        {str(f): digest(f) for f in [Path(__file__), score.REPORT, run.LOCK, DETAIL]}
    )
    return out


if __name__ == "__main__":
    rows = result()
    save(DETAIL, rows)
    out = report(rows)
    save(REPORT, out)
    for k, v in out["metrics"].items():
        print(k, v["after"])

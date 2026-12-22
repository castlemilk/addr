"""Reproduce the pixel margin and rectangular constraint against the original pairings."""

from pathlib import Path

from . import corner_score_eave_realign as paired
from . import square_eave_realign as square
from .reserve_eave_realign import OUT, WORK, digest, read, save, source

DETAIL = WORK / "final.json"
REPORT = OUT / "final.json"


def evaluate():
    if (
        read(square.LOCK) != square.signature()
        or digest(paired.DETAIL) != read(paired.REPORT)["files"][str(paired.DETAIL)]
    ):
        raise ValueError("Unsealed outputs")
    predictions = {(r["code"], r["kind"]): r for rows in read(square.PRED).values() for r in rows}
    results = read(paired.DETAIL)
    for k, rows in results.items():
        for r in rows:
            item = predictions.pop((r["code"], r["kind"]))
            if k == "upper":
                continue
            p = source.poly(item["shapes"]["before"])
            q = source.poly(item["shapes"]["after"])
            y = source.poly(r["truth"])
            g = item["g"]
            if (q - p).area * g * g > 0.001:
                raise ValueError("Added a corner")
            if k in ("edited", "accepted") and not q.equals(p):
                raise ValueError("Update local gallery")
            for d in ["values", "corners"]:
                r[d]["buffered"] = r[d]["after"]
            r["values"]["after"] = paired.earlier.grade.measure(p, q, y, g)
            r["corners"]["after"] = square.parent.loss(p, q, y, g)
    if predictions:
        raise ValueError("Missing rows")
    return results


def report(rows):
    result = paired.report(rows)
    result["files"] = {
        str(p): digest(p) for p in (Path(__file__), square.LOCK, paired.REPORT, DETAIL)
    }
    return result


if __name__ == "__main__":
    scores = evaluate()
    save(DETAIL, scores)
    result = report(scores)
    save(REPORT, result)
    print(result["metrics"]["overrun"]["after"])
    print(
        [
            (r["code"][:11], r["values"]["after"])
            for r in scores["overrun"]
            if r["corners"]["after"]["lost"] or "B5C31176" in r["code"]
        ]
    )

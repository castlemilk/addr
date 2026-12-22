"""Compare the final and first attempts on the exact same geometry and release criteria."""

import csv
from pathlib import Path

from . import bound_local_returns as frozen
from . import judge_local_returns as grade
from .reserve_local_returns import OUT, WORK, digest, read, save

REPORT = OUT / "comparison.json"
DETAIL = WORK / "comparison.json"
CSV = OUT / "changes.csv"


def evaluate():
    if read(frozen.LOCK)["files"] != frozen.signature():
        raise ValueError("Follow-up drift")
    original = grade.score()
    pred = read(frozen.PRED)
    pairs = {(r["code"], r["kind"]): r for r in pred["local"]}
    results = {}
    for k, batch in original.items():
        out = []
        for s in batch:
            key = s["code"], s["kind"]
            if k in ("accepted", "edited"):
                r = pairs.pop(key)
            else:
                r = next(v for v in pred[k.split("-")[0]] if (v["code"], v["kind"]) == key)
            y = grade.run.inp.source.poly(s["truth"])
            v = grade.run.judge.score(r, y, s["number"])
            if v["values"]["first"] != s["values"]["after"]:
                raise ValueError("Trial scores changed")
            a, b = (grade.run.inp.source.poly(r["shapes"][j]) for j in ("before", "after"))
            v.update(status=r["status"], protection=grade.run.corners.loss(a, b, y, r["g"]))
            out.append(v)
        results[k] = out
    if pairs:
        raise ValueError("Unpaired")
    return results


def main():
    out = evaluate()
    stats = grade.summary(out)
    save(DETAIL, out)
    with CSV.open("x", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ID",
                "Set",
                "Source",
                "Action",
                "Earlier IoU %",
                "First trial %",
                "Final trial %",
                "Earlier max m",
                "Final max m",
                "Miss",
                "False addition",
                "False cut",
                "Corners lost",
                "Earlier excess m²",
                "Final excess m²",
                "Earlier missing m²",
                "Final missing m²",
                "Best proposal gap m",
            ]
        )
        for k in ("edited", "accepted"):
            for r in sorted(out[k], key=lambda t: -t["values"]["after"]["maxM"]):
                p, q, r1 = (r["values"][a] for a in ["before", "after", "first"])
                w.writerow(
                    [
                        r["number"],
                        k,
                        r["code"],
                        r["status"],
                        *[round(t["iou"] * 100, 4) for t in (p, r1, q)],
                        p["maxM"],
                        q["maxM"],
                        q["maxM"] > 0.35,
                        q["falseAdd"],
                        q["falseCut"],
                        r["protection"]["lost"],
                        p["extra"],
                        q["extra"],
                        p["missing"],
                        q["missing"],
                        min(z["maxM"] for z in r["values"].values()),
                    ]
                )
    save(
        REPORT,
        dict(
            groups=stats,
            files={str(f): digest(f) for f in [Path(__file__), frozen.LOCK, DETAIL, CSV]},
        ),
    )
    for k in ["edited", "accepted", "check-filled", "check-corner", "check-intact"]:
        v = stats[k]
        print(k, v["after"], v["changes"], v["lostCorners"], v["removed"])


if __name__ == "__main__":
    main()

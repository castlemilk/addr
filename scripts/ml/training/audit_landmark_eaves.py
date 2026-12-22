"""Only downstream analysis may see the saved outline or the direct photo trace."""

import csv
from collections import Counter

import numpy as np
from shapely import Polygon

from .judge_landmark_eaves import check
from .predict_landmark_eaves import OUT, WORK, read, s, seal


def main():
    check()
    data = read(WORK / "dashboard.json")
    shifts = {z["id"]: z for z in data["summary"]["shifts"]}
    reasons = Counter()
    weak = Counter()
    audit = []
    reach = []
    for r in data["rows"]:
        if r["kind"] not in ("local", "new"):
            continue
        v = r["targets"].get(r["group"], {}).get("values", {})
        code = r["id"]
        a = dict(id=code, cohort=r["group"], photo=r["sha"], automatic=r["selected"])
        item = shifts.get(code)
        advice = "outside 33"
        if r.get("weak"):
            advice = "insufficient landmarks"
            if item:
                delta = item["after"] - item["before"]
                advice = (
                    "reject" if delta < 0 else "inconclusive" if delta < 0.01 else "review only"
                )
            weak[advice] += 1
        a.update(
            shift=advice,
            xMetres=item["metres"][0] if item else "",
            yMetres=item["metres"][1] if item else "",
            traceBefore=item["before"] if item else "",
            traceAfter=item["after"] if item else "",
        )
        status = "unscored"
        if v:
            for key in ["before", "sam_pair", "fusion", "checked"]:
                for metric in ["maxM", "iou", "missing", "extra", "falseAdd", "falseCut"]:
                    a[key + "_" + metric] = v[key][metric]
            status = "input passed"
            if v["before"]["maxM"] > 0.35:
                p = Polygon(*r["drawings"]["before"])
                q, why = s.fit(p, r["g"], r["size"], r["choices"]["paired"], 0.0)
                if not q.equals_exact(Polygon(*r["drawings"]["fusion"]), 1.0e-6):
                    raise ValueError(code)
                status = (
                    "held passing proposal"
                    if v["fusion"]["maxM"] <= 0.35
                    else "miss after fit"
                    if why == "fitted"
                    else why
                )
                if r["group"] == "edited":
                    reasons[status] += 1
                    if any(
                        v[z]["maxM"] <= 0.35
                        for z in ["fusion", "joint", "colour", "sam_pair", "solo", "rgb_only"]
                    ):
                        reach.append(code)
            elif v["fusion"]["maxM"] > 0.35:
                status = "proposal lost pass"
        a["status"] = status
        audit.append(a)
    fields = list(dict.fromkeys(k for r in audit for k in r))
    with (OUT / "items.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(audit)
    if sum(reasons.values()) != 45 or sum(weak.values()) != 33:
        raise ValueError("Score changed")

    def avg(name):
        return float(np.mean([t[name] for t in shifts.values()]))

    summary = dict(
        reasons=dict(reasons),
        uncertain=dict(weak),
        anyPassingAlternative=reach,
        before=avg("medianBefore"),
        after=avg("medianAfter"),
        beforeTrace=avg("before"),
        afterTrace=avg("after"),
        neighbours=sum(bool(r["neighbours"]) for r in data["rows"]),
        unscoredRawMoves=sum(
            r["drawings"]["fusion"] != r["drawings"]["before"]
            for r in data["rows"]
            if not r["targets"]
        ),
    )
    seal(OUT / "audit.json", summary)
    print(summary)


if __name__ == "__main__":
    main()

"""Post-score diagnostic. Only vary the existing house's map conflict, never publish a change."""

import numpy as np
from shapely import Polygon, from_wkt

from . import check_surface_parts as check
from .check_surface_parts import OUT, bank, data, model, read, write


def sensitivity():
    check.verify()
    weights = dict(np.load(OUT / "selector.npz", allow_pickle=False))
    threshold = read(OUT / "training.json")["chosen"]["threshold"]
    trials = []
    features = []
    for g in check.GROUPS:
        prior = read(check.path(g))
        predictions = read(OUT / (g + ".json"))
        index = 0
        for j in bank.jobs(g):
            inputs, near, _ = data.inputs(j)
            for row, entry in zip(bank.load(j), inputs, strict=True):
                i = index
                index += 1
                k = str(i)
                if prior.get(k, {}).get("planes") or predictions.get(k, {}).get("draft"):
                    continue
                uid = row["uid"]
                if uid != entry["uid"]:
                    raise ValueError("Wrong source")
                for pos, q in enumerate(row["parts"]):
                    if q["clearance"] != "ambiguous":
                        continue
                    p = from_wkt(entry["p"])
                    patch = Polygon(q["part"])
                    gap = min(patch.distance(n) * data.G for n in near[uid])
                    if gap <= 1.25:
                        # An earlier ambiguous pair can mask a second, closer neighbour.
                        continue
                    alt = dict(q, clearance="remote")
                    features.append(model.features(alt))
                    trials.append(
                        dict(
                            group=g,
                            index=i,
                            position=pos,
                            uid=uid,
                            distance=gap,
                            parentOverlap=max(
                                p.intersection(n).area * data.G**2 for n in near[uid]
                            ),
                            otherCheck=model.reason(alt),
                            part=q["part"],
                            outline=q["outline"],
                            inset=bool(model.inset(alt)),
                            support=q["x"][14],
                        )
                    )
    values = model.tree_predict(np.array(features, "f4"), weights)
    for x, v in zip(trials, values, strict=True):
        x["adjusted"] = float((v + x["support"]) / 2 if x["inset"] else v)
        x["wouldPass"] = bool(x["adjusted"] >= threshold and not x["otherCheck"])
    # Compare all eligible first choices. No survey-selected alternatives enter this simulation.
    passed = {}
    for x in trials:
        key = (x["group"], x["index"])
        if x["wouldPass"] and (key not in passed or passed[key]["adjusted"] < x["adjusted"]):
            passed[key] = x
    write(bank.CACHE / "parent-audit.json", trials)
    for (g, i), x in passed.items():
        scored = read(bank.CACHE / (g + "-scored.json"))[i]
        t = scored["tile"]
        a = read(check.ROOT / (t + "-inputs.json"))["items"]
        lab = read(check.ROOT / (t + "-labels.json"))
        src, ref = next(
            (a, b)
            for a, b in zip(a, lab, strict=True)
            if a["uid"] == x["uid"] == b["uid"] and b["kind"] == scored["kind"]
        )
        x["outcome"] = check.measure(from_wkt(src["p"]), from_wkt(ref["reference"]), x, data.G, [])
        x["kind"] = scored["kind"]
        print(g, i, x["uid"][3:11], x["kind"], x["outcome"]["recovered"], x["outcome"]["false"])
    write(
        OUT / "sensitivity.json",
        dict(
            stamp=check.digest(check.LOCK),
            candidateCount=len(trials),
            threshold=threshold,
            examples=list(passed.values()),
        ),
    )
    print("Ambiguous surfaces", len(trials), "passes", len(passed))


if __name__ == "__main__":
    sensitivity()

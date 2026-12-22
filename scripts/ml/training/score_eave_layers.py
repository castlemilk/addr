"""Compare sealed footprints and partitions. No local level labels are inferred."""

from collections import Counter

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import freeze_eave_layers as run
from . import train_eave_layers as fit
from .reserve_eave_layers import (
    HOLD,
    LOCAL,
    OUT,
    PREV,
    PRIOR,
    SETS,
    WORK,
    data,
    digest,
    read,
    save,
)
from .score_eave_routing import LIMIT, grade, summary

REPORT = OUT / "report.json"
CASES = WORK / "matches.json"


def verify():
    if (
        read(run.LOCK) != run.signature()
        or digest(LOCAL / "local-labels.json") != read(HOLD)["labels"]
    ):
        raise ValueError("Unsealed inputs or predictions")


def outlines(r):
    p = Polygon(r["before"], r["holes"])
    q = Polygon(r["full"]) if "full" in r else p
    if (
        not p.is_valid
        or not q.is_valid
        or q.is_empty
        or p.is_empty
        or p.difference(q).area * r["g"] ** 2 > 0.01
    ):
        raise ValueError("Unexpected cut or invalid footprint")
    return p, q


def compare(r, y):
    p, q = outlines(r)
    g = r["g"]
    row = dict(
        code=r["code"],
        decision=r["decision"],
        changed="full" in r,
        frame=r["frame"]["state"],
        overlap=r["overlap"],
    )
    a = grade(p, p, y, g)
    b = grade(p, q, y, g) if row["changed"] else a.copy()
    row["values"] = dict(before=a, after=b)
    add = q.difference(p)
    row["newM2"] = round(add.area * g * g, 3)
    row["outsideM2"] = round(add.difference(y).area * g * g, 3)
    return row


def local_targets():
    starts = {r["code"]: r for r in read(PRIOR / "predictions.json")["local"]}
    frozen = {
        r["code"]: r["values"]["trial"] for r in read(PREV / "isolated-report.json")["local"]
    }
    labels = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    seen = set()
    for r in read(run.LOCAL):
        k = r["code"]
        mark = labels[k]
        y = translate(
            Polygon(mark["ring"], mark["holes"]), *(np.array(starts[k]["origin"]) + r["pad"])
        )
        row = compare(r, y)
        if k in seen or any(
            row["values"]["before"][j] != frozen[k][j]
            for j in ("maxM", "iou", "missing", "extra")
        ):
            raise ValueError("Parent score changed " + k)
        seen.add(k)
        row["group"] = mark["group"]
        yield r, y, row
    if seen != set(labels) or len(seen) != 190:
        raise ValueError("Missing local observations")


def surface(r, top, full):
    p, q = outlines(r)
    g = r["g"]
    obj = r.get("layers", {})
    selected = obj.get("status") == "split"
    simple = Polygon(obj["simple"]) if obj.get("simple") else q
    primary = Polygon(obj["proposed"]) if selected else q
    layer = Polygon(obj["cover"]) if selected else Polygon()
    if selected and (
        not primary.is_valid
        or not layer.is_valid
        or layer.intersection(primary).area > 1e-5
        or q.symmetric_difference(primary.union(layer)).area > 1e-4
    ):
        raise ValueError("Partition altered the full footprint")
    truth = full.difference(top)
    area = layer.area
    true = layer.intersection(truth).area
    return dict(
        values={
            key: grade(p, v, top, g)
            for key, v in dict(before=p, fullOnly=q, geometric=simple, after=primary).items()
        },
        split=selected,
        candidates=obj.get("n", 0),
        wrong=selected and true < 0.65 * area,
        found=selected and true >= 0.65 * max(area, truth.area),
        lowerM2=round(truth.area * g * g, 3),
        coveredM2=round(true * g * g, 3),
        outsideM2=round((area - true) * g * g, 3),
    )


def groups(rows):
    scores = summary(rows)
    a, b = zip(*[(row["values"]["before"], row["values"]["after"]) for row in rows], strict=True)
    scores.update(
        changes=sum(r["changed"] for r in rows),
        shift=sum(r["frame"] == "shift" for r in rows),
        worse=sum(y["iou"] < x["iou"] for x, y in zip(a, b, strict=True)),
        good=sum(y["iou"] > x["iou"] for x, y in zip(a, b, strict=True)),
        lost=sum(x["maxM"] <= LIMIT < y["maxM"] for x, y in zip(a, b, strict=True)),
        won=sum(y["maxM"] <= LIMIT < x["maxM"] for x, y in zip(a, b, strict=True)),
        moreOutside=sum(y["extra"] > x["extra"] for x, y in zip(a, b, strict=True)),
        overlap=sum(r["overlap"] > 1e-6 for r in rows),
        missingDelta=round(
            sum(y["missing"] - x["missing"] for x, y in zip(a, b, strict=True)), 3
        ),
        extraDelta=round(sum(y["extra"] - x["extra"] for x, y in zip(a, b, strict=True)), 3),
    )
    return scores


def level_summary(rows):
    layers = [r["surfaces"] for r in rows]
    scores = summary(layers)
    scores.update(
        {
            k: round(sum(s[k] for s in layers), 3)
            for k in ("split", "wrong", "found", "lowerM2", "coveredM2", "outsideM2")
        }
    )
    scores.update(
        eligible=len(rows),
        options=sum(bool(s["candidates"]) for s in layers),
        worse=sum(s["values"]["after"]["iou"] < s["values"]["before"]["iou"] for s in layers),
    )
    return scores


def evaluate():
    verify()
    cases = [t for _, _, t in local_targets()]
    counts = Counter(t["group"] for t in cases)
    if counts != {"edited": 56, "accepted": 134}:
        raise ValueError("Wrong population")
    local = {k: groups([r for r in cases if r["group"] == k]) for k in counts}
    surveys = {}
    metrics = {}
    for part, items in read(run.SURVEY).items():
        rows = []
        excluded = Counter()
        for r, raw in zip(items, data(part), strict=True):
            if r["code"] != raw["input"]["id"] or r["sha"] != raw["reference"]["photo"]:
                raise ValueError("Unbound roof")
            label = raw["reference"]["policy"]
            if label not in ("intact", "separate"):
                excluded[label] += 1
                continue
            top, full = fit.truth(raw)
            if top.is_empty or full.is_empty:
                raise ValueError("No reference")
            out = compare(r, full)
            out.update(policy=label, surfaces=surface(r, top, full))
            rows.append(out)
        surveys[part] = rows
        metrics[part] = dict(
            total=len(items),
            excluded=dict(excluded),
            footprint=groups(rows),
            levels={
                k: level_summary([r for r in rows if r["policy"] == k])
                for k in ("intact", "separate")
            },
        )
    if set(metrics) != set(SETS):
        raise ValueError("Wrong roster")
    return dict(predictions=digest(run.LOCK), local=cases, metrics=local, survey=metrics), surveys


def main():
    report, survey = evaluate()
    save(CASES, survey)
    save(REPORT, dict(**report, matches=digest(CASES)))
    print(report["metrics"])


if __name__ == "__main__":
    main()

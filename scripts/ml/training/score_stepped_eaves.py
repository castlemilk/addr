"""Score final polygons, including refusals. No matching against a shifted label."""

from collections import Counter, defaultdict

import numpy as np
import shapely as shp
from shapely import Polygon
from shapely.affinity import translate

from . import freeze_stepped_eaves as run
from .score_eave_routing import LIMIT, grade, summary
from .train_stepped_eaves import OUT, PRIOR, digest, read, save


def assess(row, p, truth, g, rects, low=None):
    original = grade(p, p, truth, g)
    values = {"input": original}
    changed = "trial" in row["actions"]
    for name in run.MODES:
        if name not in row["actions"]:
            values[name] = original
            continue
        q = Polygon(row["actions"][name])
        if not q.is_valid or p.difference(q).area * g * g > 0.0001:
            raise ValueError("Bad proposal")
        values[name] = grade(p, q, truth, g)
    lower = 0.0
    if changed and low is not None:
        patch = Polygon(row["actions"]["trial"]).difference(p)
        lower = round(low.intersection(patch).area * g * g, 4)
    # Diagnostic only. Could any single generated step cover >= 2 m² of
    # real omission, with >= 65% of the new area inside the reference?
    status = "unchanged"
    if original["maxM"] > LIMIT:
        status = "no usable patch"
        if row["reason"] == "protected":
            status = "protected"
        elif rects:
            regions = shp.polygons(np.asarray(rects))
            good = shp.area(shp.intersection(regions, truth.difference(p)))
            if ((good * g * g >= 2) & (good / shp.area(regions) >= 0.65)).any():
                status = "usable patch skipped"
    if changed:
        trial = values["trial"]
        if trial["falseAdd"]:
            status = "false addition"
        elif trial["maxM"] > LIMIT:
            status = "partial"
        else:
            status = "pass"
    return dict(
        code=row["code"],
        values=values,
        stage=status,
        reason=row["reason"],
        changed=changed,
        lower=lower,
    )


def collect():
    if run.signature() != read(run.LOCK):
        raise ValueError("Lock mismatch")
    data = read(run.PRED)
    rects = read(run.CAND)
    grouped = defaultdict(list)
    original = read(PRIOR / "report.json")
    labelpath = run.local.FOLDER / "local-labels.json"
    if digest(labelpath) != original["localLabels"]:
        raise ValueError("Changed answers")
    refs = {a["id"]: a for a in read(labelpath)}
    parent = {a["code"]: a for a in read(PRIOR / "predictions.json")["local"]}
    if set(refs) != set(parent) or len(parent) != 190:
        raise ValueError("Missing locals")
    for row in data["local"]:
        code = row["code"]
        b = parent[code]
        label = refs[code]
        if label["photo"] != b["sha"]:
            raise ValueError("Image mismatch")
        p = Polygon(b["before"], b["holes"])
        t = translate(Polygon(label["ring"], label["holes"]), *b["origin"])
        group = "local_" + label["group"]
        grouped[group].append(assess(row, p, t, b["g"], rects[code]))
    for group in ("local_edited", "local_accepted"):
        before = {r["code"]: r["values"]["input"] for r in original["grouped"][group]}
        if before != {r["code"]: r["values"]["input"] for r in grouped[group]}:
            raise ValueError("Not the original baseline")
    rows = {k: dict(run.cal.tasks(k)) for k in run.TEST}
    for row in data["survey"]:
        d = rows[row["site"]][row["index"]]
        if d["input"]["image"]["sha256"] != row["image"]:
            raise ValueError("Wrong survey")
        t, low, _, g, _ = run.cal.bank.survey(d)
        p = Polygon(row["before"])
        grouped[row["kind"]].append(assess(row, p, t, g, rects[row["code"]], low))
    if (
        len(grouped["clean"]) != sum(len(grp) for grp in rows.values())
        or len(grouped["wing"]) != 133
    ):
        raise ValueError("Incomplete held-out set")
    return grouped


def stats(rows):
    counts = summary(rows)
    a, b = counts["input"], counts["trial"]
    delta = {
        r["code"]: round(r["values"]["trial"]["iou"] - r["values"]["input"]["iou"], 6)
        for r in rows
        if r["changed"]
    }
    lost = [
        r["code"]
        for r in rows
        if r["values"]["input"]["maxM"] <= LIMIT < r["values"]["trial"]["maxM"]
    ]
    won = [
        r["code"]
        for r in rows
        if r["values"]["trial"]["maxM"] <= LIMIT < r["values"]["input"]["maxM"]
    ]
    return dict(
        scores=counts,
        stage=Counter(r["stage"] for r in rows),
        delta=delta,
        won=won,
        lost=lost,
        failures=sum(r["lower"] > 0.01 for r in rows),
        improved=bool(b["iou"] > a["iou"] and b["missing"] < a["missing"]),
    )


def run_score():
    groups = collect()
    results = {k: stats(v) for k, v in groups.items()}
    protection = {
        v["code"] for v in read(PRIOR / "extent.json")["audit"] if v["number"] in (227, 238)
    }
    if len(protection) != 2 or any(
        a["changed"]
        for k, v in groups.items()
        if k.startswith("local_")
        for a in v
        if a["code"] in protection
    ):
        raise ValueError("Protected cases")
    reasons = []
    for name, x in results.items():
        if (
            x["scores"]["trial"]["falseAdd"]
            or x["lost"]
            or x["failures"]
            or any(d < 0 for d in x["delta"].values())
        ):
            reasons.append(name + " regression")
        if name in ("local_edited", "wing") and not x["improved"]:
            reasons.append(name + " no gain")
    save(
        OUT / "report.json",
        dict(lock=digest(run.LOCK), summary=results, hold=reasons, groups=groups),
    )
    for k, r in results.items():
        print(k, r["stage"], r["scores"]["trial"], "wins", len(r["won"]))
    print("Hold", reasons)


if __name__ == "__main__":
    run_score()

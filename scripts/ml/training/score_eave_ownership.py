"""Join unchanged references only after the paired output lock."""

from collections import Counter, defaultdict

from shapely import Polygon
from shapely.affinity import translate

from . import freeze_eave_ownership as run
from .reserve_eave_ownership import (
    LOCAL,
    OUT,
    PARENT,
    PRIOR,
    SPLIT,
    WORK,
    bank,
    digest,
    read,
    save,
)
from .score_eave_routing import LIMIT, grade, summary

MODES = ("input", "prior", "edges", "rank", "joint", "trial")


def judge(p, y, row, lower=None):
    g = row["g"]

    def measure(q):
        mark = grade(p, q, y, g)
        cut = p.difference(q)
        mark["falseCut"] = bool(
            cut.area * g * g > 0.01 and cut.intersection(y).area > 0.35 * cut.area
        )
        mark["level"] = (
            0 if lower is None else round(q.difference(p).intersection(lower).area * g * g, 4)
        )
        return mark

    original = measure(p)
    v = {
        k: measure(Polygon(row["actions"][k])) if k in row["actions"] else original for k in MODES
    }
    return dict(
        code=row["code"],
        values=v,
        decision=row["reason"],
        change="trial" in row["actions"],
        overlap=row["overlap"],
    )


def analyse():
    if run.signature() != read(run.LOCK):
        raise ValueError("Unsealed predictions")
    grouped = defaultdict(list)
    audit = {}
    roster = read(SPLIT)
    records = read(run.CASES)["local"]
    if digest(LOCAL / "local-labels.json") != roster["labels"]:
        raise ValueError("Changed human edits")
    prior = read(PRIOR / "predictions.json")
    start = {r["code"]: r for r in prior["local"]}
    old = read(PARENT / "report.json")
    problems = {
        a["code"]
        for k in ("local_edited", "local_accepted")
        for a in old["groups"][k]
        if a["stage"] == "no usable patch"
    }
    refs = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    if len(records) != 190 or set(start) != set(refs) or len(problems) != 34:
        raise ValueError("Comparison roster")
    for row in records:
        k = row["code"]
        a = start[k]
        z = refs[k]
        p = Polygon(a["before"], a["holes"])
        if (
            not p.equals_exact(Polygon(row["before"], row["holes"]), 1e-5)
            or z["photo"] != a["sha"]
        ):
            raise ValueError("Local frame")
        y = translate(Polygon(z["ring"], z["holes"]), *a["origin"])
        r = judge(p, y, row)
        grouped["local_" + z["group"]].append(r)
        if k in problems:
            options = [grade(p, Polygon(q), y, row["g"]) for q in row["options"]]
            init = r["values"]["input"]
            useful = [i for i, t in enumerate(options) if t["iou"] > init["iou"] + 0.00001]
            stage = "no improvement possible from candidates"
            if useful:
                if row["trace"]["best"] not in useful:
                    stage = "rank"
                else:
                    stage = "evidence"
            after = r["values"]["trial"]
            if r["change"]:
                stage = (
                    "pass"
                    if after["maxM"] <= LIMIT
                    else ("partial" if after["iou"] > init["iou"] else "worse")
                )
            audit[k] = dict(
                stage=stage,
                candidates=len(options),
                gain=len(useful),
                best=max([init["iou"]] + [v["iou"] for v in options]),
                shortfall=init["missing"],
                substantial=init["substantial"],
                excess=init["extra"],
            )
    rows = read(run.PRED)
    source = {s: bank.roster(s) for s in (*run.prior.run.TEST, "repeat")}
    for row in rows["history"]:
        site = row["site"]
        _, raw = source[site][row["index"]]
        target, level, _, _, _ = bank.survey(raw)
        group = ("previous_" if site == "repeat" else "older_") + row["kind"]
        grouped[group].append(judge(Polygon(row["before"]), target, row, level))
    excluded = Counter()
    for survey in run.fresh():
        trial = rows["cities"][survey["input"]["id"]]
        if isinstance(trial, str):
            excluded[trial] += 1
            continue
        t, low, _, _, _ = bank.survey(survey)
        for row in trial:
            grouped["cities_" + row["kind"]].append(judge(Polygon(row["before"]), t, row, low))
    if len(grouped["cities_intact"]) + sum(excluded.values()) != len(roster["cases"]):
        raise ValueError("City omissions")
    return grouped, audit, excluded


def totals(rows):
    totals = summary(rows)
    for name in MODES:
        d = totals[name]
        d["falseCut"] = sum(a["values"][name]["falseCut"] for a in rows)
        d["wrongLevel"] = sum(a["values"][name]["level"] > 0.01 for a in rows)
    wins = []
    loss = []
    improved = []
    worse = []
    issues = []
    for r in rows:
        a = r["values"]["input"]
        b = r["values"]["trial"]
        k = r["code"]
        if a["maxM"] > LIMIT >= b["maxM"]:
            wins.append(k)
        if b["maxM"] > LIMIT >= a["maxM"]:
            loss.append(k)
        if b["iou"] > a["iou"]:
            improved.append(k)
        if b["iou"] < a["iou"]:
            worse.append(k)
        if b["falseCut"] or b["falseAdd"] or b["level"] > 0.01 or r["overlap"] > 0.01:
            issues.append(k)
    return dict(
        metrics=totals,
        passGains=wins,
        lostPass=loss,
        better=improved,
        worse=worse,
        conflict=issues,
        drawn=sum(v["change"] for v in rows),
        crossings=sum(r["overlap"] > 0.01 for r in rows),
    )


def main():
    grouped, audit, excluded = analyse()
    results = {k: totals(rows) for k, rows in grouped.items()}
    parent = read(PARENT / "audit.json")["scores"]
    for key, group in [
        ("local_edited", "local_edited"),
        ("local_accepted", "local_accepted"),
        ("previous_clean", "replica_clean"),
        ("previous_wing", "replica_wing"),
        ("older_clean", "replay_clean"),
        ("older_wing", "replay_wing"),
    ]:
        for a, b in [("input", "input"), ("prior", "trial")]:
            if any(
                results[key]["metrics"][a][k] != v for k, v in parent[group]["scores"][b].items()
            ):
                raise ValueError(("Parent drift", key, a))
    failures = []
    for key, z in results.items():
        if z["worse"] or z["lostPass"] or z["conflict"] or z["crossings"]:
            failures.append(key)
        print(key, z["drawn"], len(z["better"]), len(z["worse"]), z["metrics"]["trial"]["misses"])
    if not results["local_edited"]["passGains"]:
        failures.append("no local pass")
    if not results["cities_corner"]["passGains"]:
        failures.append("no independent gain")
    save(WORK / "detailed.json", grouped)
    save(
        OUT / "report.json",
        dict(
            lock=digest(run.LOCK),
            metrics=results,
            failureGroups=failures,
            excluded=excluded,
            diagnosis=audit,
            local=grouped["local_edited"],
            details=digest(WORK / "detailed.json"),
        ),
    )


if __name__ == "__main__":
    main()

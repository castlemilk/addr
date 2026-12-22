"""Evaluate the locked follow-up. Keep local replay, synthetic inputs and archived inputs separate."""

from collections import Counter, defaultdict

from shapely import Polygon
from shapely.affinity import translate

from . import confirm_eave_ownership as check
from . import score_eave_ownership as original
from .reserve_eave_ownership import LOCAL, OUT, PRIOR, WORK, bank, digest, read, save

# Adapt the four paired modes to the frozen judge. Omitted outputs are
# deliberately scored as the original outline, including every refusal.
COMPARE = {
    "input": "input",
    "prior": "prior",
    "first": "rank",
    "identity": "edges",
    "trial": "trial",
}


def judge(row, y, level=None):
    p = Polygon(row["before"], row.get("holes", []))
    actions = {COMPARE[k]: v for k, v in row["actions"].items()}
    if any(not Polygon(q).is_valid for q in actions.values()):
        raise ValueError("Bad outline")
    return original.judge(p, y, {**row, "actions": actions}, level)


def evaluate():
    if check.signature() != read(check.LOCK):
        raise ValueError("Follow-up seal")
    groups = defaultdict(list)
    rejection = Counter()
    examples = read(check.LOCAL_ROWS)
    start = {r["code"]: r for r in read(PRIOR / "predictions.json")["local"]}
    marks = {v["id"]: v for v in read(LOCAL / "local-labels.json")}
    if len(examples) != len(marks) or {a["code"] for a in examples} != set(marks):
        raise ValueError("Missing local case")
    for r in examples:
        uid = r["code"]
        a = start[uid]
        z = marks[uid]
        if z["photo"] != a["sha"] or not Polygon(r["before"], r["holes"]).equals_exact(
            Polygon(a["before"], a["holes"]), 1e-5
        ):
            raise ValueError("Frame")
        y = translate(Polygon(z["ring"], z["holes"]), *a["origin"])
        groups["local_" + z["group"]].append(judge(r, y))
    rows = read(check.FOLLOW)
    source = {s: bank.roster(s) for s in (*check.run.prior.run.TEST, "repeat")}
    for r in rows["history"]:
        site = r["site"]
        _, raw = source[site][r["index"]]
        t, low, _, _, _ = bank.survey(raw)
        group = ("previous_" if site == "repeat" else "older_") + r["kind"]
        groups[group].append(judge(r, t, low))
    for name, stream in [("cities", check.run.fresh()), ("additional", check.hold.data())]:
        for record in stream:
            variants = rows[name][record["input"]["id"]]
            if isinstance(variants, str):
                rejection[name + " " + variants] += 1
                continue
            t, low, _, _, _ = bank.survey(record)
            kinds = [r["kind"] for r in variants]
            if kinds.count("intact") != 1 or len(set(kinds)) != len(kinds):
                raise ValueError("Bad pairing")
            for r in variants:
                groups[name + "_" + r["kind"]].append(judge(r, t, low))
        if len(groups[name + "_intact"]) + sum(
            n for k, n in rejection.items() if k.startswith(name + " ")
        ) != len(rows[name]):
            raise ValueError("Dropped roofs")
    return groups, rejection


def main():
    groups, rejection = evaluate()
    trial = read(OUT / "report.json")["metrics"]
    metrics = {}
    veto = []
    for name, rows in groups.items():
        result = original.totals(rows)
        result["metrics"] = {k: result["metrics"][v] for k, v in COMPARE.items()}
        m = result["metrics"]
        if name in trial:
            for a, b in [("input", "input"), ("first", "trial")]:
                if m[a] != trial[name]["metrics"][b]:
                    raise ValueError(("first trial drift", name, a))
        if (
            result["worse"]
            or result["lostPass"]
            or result["crossings"]
            or result["conflict"]
            or m["trial"]["extra"] > m["input"]["extra"]
        ):
            veto.append(name)
        metrics[name] = result
        for row in rows:
            row["values"] = {k: row["values"][v] for k, v in COMPARE.items()}
        print(
            name,
            len(rows),
            result["drawn"],
            len(result["better"]),
            len(result["worse"]),
            m["trial"]["misses"],
        )
    if not metrics["local_edited"]["passGains"]:
        veto.append("no local pass")
    if not metrics["additional_corner"]["passGains"]:
        veto.append("no additional pass")
    details = WORK / "follow-scores.json"
    save(details, groups)
    save(
        OUT / "comparison.json",
        dict(
            lock=digest(check.LOCK),
            excluded=rejection,
            metrics=metrics,
            details=digest(details),
            veto=veto,
            local=groups["local_edited"] + groups["local_accepted"],
        ),
    )


if __name__ == "__main__":
    main()

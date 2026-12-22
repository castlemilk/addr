"""Evaluate the learned eave stage without auto-applying any earlier wing drafts.

Invoke with freeze before score. All inputs use the earlier sealed scoring frame.
"""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely import Polygon
from shapely.affinity import translate

from . import assess_eave_ownership as paired
from . import confirm_eave_ownership as check
from . import replica_eave_ownership as last
from .reserve_eave_ownership import LOCAL, OUT, PRIOR, WORK, bank, digest, read, save

LOCK = OUT / "isolated-lock.json"
FIXED = WORK / "isolated.json"
RECORD = OUT / "isolated-local.json"
RESULT = OUT / "isolated-report.json"


def select(reason, trace):
    if reason in ("prior", "continued"):
        return False, "earlier wing for review"
    if reason in ("original detector", "both ends and middle"):
        return True, reason
    if reason == "needs more evidence" and trace["kind"] == "corner":
        old, new = trace["support"][2:4]
        if old <= 0.2 and new >= 0.9 and trace["score"] >= 0.9:
            return True, "two eaves"
    return False, reason


def isolate(row):
    # A proposal can only come from the already checked map and shape intersection.
    use, reason = select(row["reason"], row["trace"])
    opts = row["actions"]
    output = {}
    if "trial" in opts:
        output["prior"] = opts["trial"]
    if use:
        output["trial"] = opts["identity"]
    return {**row, "reason": reason, "actions": output}


def signature():
    if check.signature() != read(check.LOCK):
        raise ValueError("Changed trial")
    files = [
        check.LOCK,
        OUT / "comparison.json",
        last.MANIFEST,
        last.CONTEXT,
        Path(last.__file__),
        Path(__file__),
        RECORD,
        FIXED,
    ]
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}


def remap(items):
    return {k: [isolate(r) for r in v] if isinstance(v, list) else v for k, v in items.items()}


def freeze():
    if digest(last.CONTEXT) != read(last.MANIFEST)["context"]:
        raise ValueError("Map mismatch")
    ctx = read(last.CONTEXT)
    rows = read(check.FOLLOW)
    save(RECORD, [isolate(r) for r in read(check.LOCAL_ROWS)])
    jobs = ((r, ctx[r["input"]["id"]]) for r in last.data())
    with ProcessPoolExecutor(5, initializer=check.run.init) as pool:
        replica = dict(pool.map(check.candidates, jobs, chunksize=8))
    if set(replica) != set(ctx):
        raise ValueError("Omissions")
    save(
        FIXED,
        dict(
            history=[isolate(r) for r in rows["history"]],
            replica=remap(replica),
            additional=remap(rows["additional"]),
            cities=remap(rows["cities"]),
        ),
    )
    save(LOCK, signature())
    print(digest(LOCK))


def measure(r, y, low=None):
    # Three-way paired comparison against the same input and the combined trial.
    z = paired.judge(r, y, low)
    if not Polygon(r["before"], r.get("holes", [])).is_valid:
        raise ValueError("Invalid start")
    return z


def score():
    if read(LOCK) != signature():
        raise ValueError("Unsealed")
    rows = read(FIXED)
    start = {r["code"]: r for r in read(PRIOR / "predictions.json")["local"]}
    refs = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    groups = defaultdict(list)
    dropped = Counter()
    local = read(RECORD)
    if len(local) != len(refs) or {r["code"] for r in local} != set(refs):
        raise ValueError("Coverage")
    for r in local:
        k = r["code"]
        y = refs[k]
        t = translate(Polygon(y["ring"], y["holes"]), *start[k]["origin"])
        groups["local_" + y["group"]].append(measure(r, t))
    historic = {s: bank.roster(s) for s in (*check.run.prior.run.TEST, "repeat")}
    for r in rows["history"]:
        site = r["site"]
        _, raw = historic[site][r["index"]]
        t, low, _, _, _ = bank.survey(raw)
        group = ("previous_" if site == "repeat" else "older_") + r["kind"]
        groups[group].append(measure(r, t, low))
    for name, data in [
        ("cities", check.run.fresh()),
        ("additional", check.hold.data()),
        ("replica", last.data()),
    ]:
        for record in data:
            variants = rows[name][record["input"]["id"]]
            if isinstance(variants, str):
                dropped[name + " " + variants] += 1
                continue
            t, low, _, _, _ = bank.survey(record)
            for r in variants:
                groups[name + "_" + r["kind"]].append(measure(r, t, low))
        if len(groups[name + "_intact"]) + sum(
            v for k, v in dropped.items() if k.startswith(name + " ")
        ) != len(rows[name]):
            raise ValueError("Missing cases")
    previous = read(OUT / "comparison.json")["metrics"]
    all_metrics = {}
    failures = []
    for k, records in groups.items():
        block = paired.original.totals(records)
        for row in records:
            row["values"] = {v: row["values"][v] for v in ("input", "prior", "trial")}
        m = block["metrics"] = {v: block["metrics"][v] for v in ("input", "prior", "trial")}
        if k in previous and (
            m["input"] != previous[k]["metrics"]["input"]
            or m["prior"] != previous[k]["metrics"]["trial"]
        ):
            raise ValueError("Comparison drift")
        all_metrics[k] = block
        if (
            block["lostPass"]
            or block["worse"]
            or block["conflict"]
            or block["crossings"]
            or m["trial"]["extra"] > m["input"]["extra"]
        ):
            failures.append(k)
        print(
            k,
            len(records),
            block["drawn"],
            len(block["worse"]),
            m["trial"]["misses"],
            m["trial"]["falseAdd"],
        )
    for k in ("local_edited", "replica_corner", "replica_archived"):
        if not all_metrics[k]["passGains"]:
            failures.append("no new pass on " + k)
    scores = WORK / "isolated-scores.json"
    save(scores, groups)
    save(
        RESULT,
        dict(
            lock=digest(LOCK),
            details=digest(scores),
            metrics=all_metrics,
            excluded=dropped,
            veto=failures,
            local=groups["local_edited"] + groups["local_accepted"],
        ),
    )


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()

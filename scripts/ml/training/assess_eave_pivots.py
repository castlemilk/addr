"""Update only the final map choice. Verify that frozen alternative drawings match."""

import pickle
from collections import Counter, defaultdict

from . import judge_eave_pivots as grade
from . import returns_eave_pivots as rev
from .reserve_eave_pivots import INPUT, OUT, WORK, base, confirm, digest, read, seal

ITEMS = WORK / "checked.json"
SCORE = OUT / "final.json"


def main():
    if rev.signature() != read(rev.LOCK)["files"]:
        raise ValueError("Integrity")
    confirm(read(grade.frozen.LOCK)["files"])
    q = read(grade.RESULT)
    if q["items"] != digest(grade.ITEMS) or q["judge"] != digest(grade.__file__):
        raise ValueError("Prior scores changed")
    old = read(grade.ITEMS)
    rows = read(INPUT)["rows"] | read(grade.frozen.proposal.EXTRA)
    bank = pickle.loads(grade.frozen.proposal.BANK.read_bytes())
    outputs = read(rev.PRED)
    target = read(base.PRIOR / "reach.json")["cases"]
    groups = defaultdict(list)
    changes = []
    for k, r in old.items():
        out = outputs[k]
        revised = out["final"] != r["drawings"]["final"]
        if revised:
            ref = {a: b for a, b in r.items() if a in ("group", "truth", "title", "alt", "mode")}
            v = grade.grade(rows[k], out, bank[k], ref, rows)
            assert v["values"]["trial"] == r["values"]["final"]
            old[k] = v
        else:
            v = r
            v.update(picks=out["picks"], reason=out["reason"])
            for field in ("drawings", "values", "alternate"):
                if field in v:
                    v[field]["trial"] = v[field]["final"]
        if v["values"]["final"]["changed"]:
            changes.append(k)
        group = v["group"]
        groups[group].append(v)
        if k in target:
            groups["target"].append(v)
        if group in ("edited", "accepted"):
            groups["local"].append(v)
        if "alternate" in v:
            groups[group + "_photo"].append(dict(values=v["alternate"]))
        if "mode" in v:
            if group == "new":
                groups["new_" + v["mode"]].append(v)
            else:
                groups["prior_" + ("clean" if v["mode"] == "intact" else "damage")].append(v)
    stats = {g: grade.judge.summarize(v) for g, v in groups.items()}
    for k, z in stats.items():
        assert z["trial"] == q["stats"][k]["final"]
    counts = {
        g: dict(Counter(r["firstFailure"] for r in groups[g])) for g in ("edited", "new", "target")
    }
    seal(ITEMS, old)
    seal(
        SCORE,
        dict(
            items=digest(ITEMS),
            trial=digest(grade.RESULT),
            lock=digest(rev.LOCK),
            stats=stats,
            changed=changes,
            failures=counts,
        ),
    )
    print(counts)
    print("Changes", [k for k in changes if not k.startswith("test")])
    for key in ("edited", "accepted", "new", "prior_damage"):
        v = stats[key]["final"]
        print(
            key,
            {
                j: v[j]
                for j in ("misses", "falseAdd", "falseCut", "lost", "gained", "changed", "iou")
            },
        )


if __name__ == "__main__":
    main()

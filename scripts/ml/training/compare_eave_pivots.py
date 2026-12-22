"""Apply the same judge to both frames after the final two-end proposals are immutable."""

import pickle
from collections import Counter, defaultdict

from . import joint_eave_pivots as run
from . import judge_eave_pivots as primary
from .reserve_eave_pivots import INPUT, OUT, WORK, base, digest, read, seal

ITEMS = WORK / "comparison.json"
SCORE = OUT / "comparison-stable.json"


def main():
    if (
        read(run.LOCK)["files"] != run.signature()
        or digest(run.checked.ITEMS) != read(run.checked.SCORE)["items"]
    ):
        raise ValueError("Changed files")
    output = read(run.PRED)
    old = read(run.checked.ITEMS)
    rows = read(INPUT)["rows"] | read(run.core.proposal.EXTRA)
    choices = pickle.loads(run.core.proposal.BANK.read_bytes())
    target = read(base.PRIOR / "reach.json")["cases"]
    counts = Counter()
    groups = defaultdict(list)
    changed = []
    values = {}
    for k, r in old.items():
        ref = {a: r[a] for a in ("truth", "title", "group", "mode", "alt") if a in r}
        z = primary.grade(rows[k], output[k], choices[k], ref, rows)
        assert z["values"]["checked"] == r["values"]["final"]
        for idx in ("before", "learned", "visual", "diagnostic", "trial"):
            assert z["values"][idx] == r["values"][idx]
        if z["values"]["final"]["changed"]:
            changed.append(k)
        values[k] = z
        group = z["group"]
        groups[group].append(z)
        if k in target:
            groups["target"].append(z)
        if group in ("edited", "accepted"):
            groups["local"].append(z)
        if group == "edited":
            counts[z["firstFailure"]] += 1
        if "alternate" in z:
            groups[group + "_photo"].append(dict(values=z["alternate"]))
        if "mode" in z:
            if group == "new":
                groups["new_" + z["mode"]].append(z)
            else:
                groups["prior_" + ("clean" if z["mode"] == "intact" else "damage")].append(z)
    stats = {k: primary.judge.summarize(zz) for k, zz in groups.items()}
    seal(ITEMS, values)
    seal(
        SCORE,
        dict(
            items=digest(ITEMS),
            lock=digest(run.LOCK),
            changed=changed,
            stats=stats,
            failures=counts,
        ),
    )
    for k in (
        "edited",
        "accepted",
        "previous",
        "prior_damage",
        "prior_clean",
        "new",
        "new_tilt",
        "new_pair",
    ):
        b = stats[k]["final"]
        print(k, b["misses"], b["falseAdd"], b["falseCut"], b["worse"], b["iou"])


if __name__ == "__main__":
    main()

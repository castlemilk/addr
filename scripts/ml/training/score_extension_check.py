"""Independent confirmation. Report the human queue separately from outlined results."""

import csv
from unittest.mock import patch

from . import judge_attachment_seams as score
from .freeze_extension_check import (
    NAME,
    OUT,
    SETS,
    base,
    digest,
    first,
    frozen,
    jobs,
    prior,
    read,
    registered,
    signature,
    write,
)
from .reserve_extension_check import CACHE

MODES = ("before", "baseline", "trial", "proposed", "straight")


def check():
    score.check()
    sig = read(OUT / "locked.json")
    if (
        sig["rule"] != signature()
        or sig["inputs"] != digest(prior.DEST / NAME / "baseline.json")
        or any(frozen(g) != sig["drawings"][g] for g in SETS)
    ):
        raise ValueError("Unfrozen shapes")


def group(g):
    with patch.multiple(
        score,
        OUT=OUT,
        CACHE=CACHE,
        base=base,
        registered=registered,
        jobs=jobs,
        MODES=(*MODES, "deferred"),
    ):
        rows = score.judge(g)
    results = read(OUT / (g + "-drawings.json"))
    original = base(g)
    old = read(first.CACHE / (g + "-scores.json")) if g != NAME else None
    for i, row in enumerate(rows):
        option = row.pop("deferred")
        row["deferred"] = original[i]["action"]
        if old and (old[i]["baseline"] != row["baseline"] or old[i]["proposed"] != row["trial"]):
            raise ValueError("Trial drift")
        d = results.get(str(i), {})
        if d.get("order"):
            assert d["deferred"] and not d["proposed"] and not d["baseline"]
            row["queue"] = option
            row["order"] = d["order"]
    write(CACHE / (g + "-scores.json"), rows)
    print(g, len(rows), flush=True)
    return rows


def main():
    check()
    local = read(first.OUT / "local.json")
    assert len(local["scores"]) == 190 and all(
        r["metrics"]["prior"] == r["metrics"]["new"] for r in local["scores"]
    )
    all_rows = [r for g in (NAME, *first.SETS) for r in group(g)]
    report = dict(local=local["stats"], sealed=digest(OUT / "locked.json"))
    for name, groups in [
        ("confirmation", (NAME,)),
        ("first", first.GROUPS),
        ("regression", prior.GROUPS),
        ("history", prior.SETS),
        ("wall", ("wall",)),
    ]:
        rows = [r for r in all_rows if r["group"] in groups]
        with patch.object(score, "MODES", MODES):
            report[name] = stat = score.stats(rows)
        q = [r["queue"] for r in rows if "queue" in r]
        stat["queue"] = dict(
            total=len(q), match=sum(r["recovered"] for r in q), wrong=sum(r["false"] for r in q)
        )
        if name in ("first", "confirmation", "regression", "history"):
            print(name, stat["misses"], stat["queue"])
            for m in ("baseline", "trial", "proposed"):
                a = stat["level"][m]
                b = stat["intact"][m]
                print(
                    m,
                    a["misses"],
                    a["false"],
                    b["false"],
                    round(a["iou"] * 100, 3),
                    round(a["matchedM2"], 2),
                    round(b["excessM2"], 2),
                )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        cols = ["group", "tile", "index", "uid", "kind", "reason", "miss", "order"]
        fields = list(all_rows[0]["before"])
        writer = csv.writer(f)
        writer.writerow(cols + [k + "_" + j for k in (*MODES, "queue") for j in fields])
        writer.writerows(
            [
                [r.get(k, "") for k in cols]
                + [r.get(k, {}).get(j, "") for k in (*MODES, "queue") for j in fields]
                for r in all_rows
            ]
        )


if __name__ == "__main__":
    main()

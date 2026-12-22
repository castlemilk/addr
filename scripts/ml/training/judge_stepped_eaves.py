"""Paired evaluation. A provisional extension counts in the trial, never as a final eave."""

from collections import defaultdict

from shapely import Polygon
from shapely.affinity import translate

from . import replicate_stepped_eaves as second
from . import score_stepped_eaves as first
from .score_eave_routing import LIMIT, grade, summary
from .train_stepped_eaves import OUT, PRIOR, bank, digest, read, save


def judge(rows):
    before = {a["code"]: a for a in read(PRIOR / "predictions.json")["local"]}
    labels = {a["id"]: a for a in read(first.run.local.FOLDER / "local-labels.json")}
    groups = defaultdict(list)
    rosters = {k: bank.roster(k) for k in [*first.run.TEST, "repeat"]}
    for row in rows:
        code = row["code"]
        if "site" in row:
            site = row["site"]
            _, example = rosters[site][row["index"]]
            if row["image"] != example["input"]["image"]["sha256"]:
                raise ValueError("Wrong source")
            group = ("replica_" if site == "repeat" else "replay_") + row["kind"]
            target, lower, _, g, _ = bank.survey(example)
            p = Polygon(row["before"])
        else:
            b = before[code]
            y = labels[code]
            target = translate(Polygon(y["ring"], y["holes"]), *b["origin"])
            p = Polygon(b["before"], b["holes"])
            lower = None
            g = b["g"]
            group = "local_" + y["group"]
        q = Polygon(row["proposal"]) if row["proposal"] else p
        trial = q if row["accepted"] else p
        low = (
            0 if lower is None else round(trial.difference(p).intersection(lower).area * g * g, 4)
        )
        base = grade(p, p, target, g)
        earlier = grade(p, q, target, g) if row["proposal"] else base
        values = {
            "input": base,
            "initial": earlier,
            "trial": earlier if row["accepted"] else base,
        }
        groups[group].append(
            dict(
                code=code,
                changed=row["accepted"],
                reason=row["decision"],
                lower=low,
                values=values,
            )
        )
    return groups


def main():
    if second.signature() != read(second.LOCK):
        raise ValueError("Mismatched inference")
    first.collect()
    groups = judge(read(second.OUTPUT))
    if (
        len(groups["local_edited"]) != 56
        or len(groups["local_accepted"]) != 134
        or len(groups["replica_clean"]) != 1103
    ):
        raise ValueError("Incomplete set")
    protected = {
        a["code"] for a in read(PRIOR / "extent.json")["audit"] if a["number"] in (227, 238)
    }
    if len(protected) != 2 or any(
        a["changed"] for rows in groups.values() for a in rows if a["code"] in protected
    ):
        raise ValueError("Protected change")
    scores = {}
    failures = []
    for name, rows in groups.items():
        stats = summary(rows)
        wins = []
        losses = []
        changed = []
        for r in rows:
            a, b = r["values"]["input"], r["values"]["trial"]
            if r["changed"]:
                changed.append(r)
            if a["maxM"] > LIMIT >= b["maxM"]:
                wins.append(r["code"])
            if (
                a["maxM"] <= LIMIT < b["maxM"]
                or a["iou"] > b["iou"]
                or b["falseAdd"]
                or r["lower"] > 0.01
            ):
                losses.append(r["code"])
        scores[name] = dict(scores=stats, won=wins, regressions=losses, changed=changed)
        if losses or (
            name in ("replica_wing", "local_edited")
            and stats["trial"]["iou"] <= stats["input"]["iou"]
        ):
            failures.append(name)
        print(name, stats["trial"], len(changed), len(losses))
    save(
        OUT / "second-report.json",
        dict(scores=scores, lock=digest(second.LOCK), failures=failures),
    )


if __name__ == "__main__":
    main()

"""Reconcile mapped-neighbour exclusions and independent visual evidence without retuning."""

from pathlib import Path

from shapely import Polygon, union_all
from shapely.affinity import translate

from . import judge_stepped_eaves as judge
from . import neighbours_stepped_eaves as mapped
from . import replicate_stepped_eaves as run
from .score_eave_routing import LIMIT, summary
from .train_stepped_eaves import OUT, PRIOR, WORK, digest, read, save


def readers():
    archive = OUT / "independent.json"
    if archive.exists():
        items = read(archive)
    else:
        items = []
        for name, source in [("blind", "reader"), ("challenge", "challenge")]:
            meta = read(WORK / (name + "-map.json"))
            rows = read(WORK / ("blind.json" if name == "blind" else "challenge_read.json"))
            if len(rows) != len(meta) or set(meta) != {a["code"] for a in rows}:
                raise ValueError("Missing read")
            for a in rows:
                n, k, sha = meta[a["code"]]
                if digest(WORK / source / (a["code"] + ".png")) != sha or sha != a["sha"]:
                    raise ValueError("Wrong blind image")
                items.append(dict(number=n, uid=k, session=name, **a))
        save(archive, items)
    return items


def challenge(rows):
    photos = readers()
    original = {u["code"]: u for u in read(run.run.PRED)["local"]}
    result = {}
    for row in rows:
        if "site" in row or not row["proposal"]:
            continue
        uid = row["code"]
        log = original[uid]
        added = translate(Polygon(log["selected"]["patch"]), log["pad"], log["pad"])
        reviews = {}
        for reviewer in photos:
            if reviewer["uid"] != uid:
                continue
            if reviewer["sha"] != row["image"]:
                raise ValueError("Blind image mismatch")
            main = Polygon(reviewer["points"])
            attachments = union_all([Polygon(z) for z in reviewer.get("attached", [])])
            if not main.is_valid or not attachments.is_valid:
                raise ValueError("Invalid blind ring")
            reviews[reviewer["session"]] = dict(
                main=round(added.intersection(main).area / added.area, 4),
                separate=round(added.intersection(attachments).area / added.area, 4),
            )
        result[uid] = dict(
            reads=reviews,
            agreed=len(reviews) == 2
            and all(r["main"] >= 0.8 and r["separate"] <= 0.05 for r in reviews.values()),
        )
    return result


def main():
    if run.signature() != read(run.LOCK):
        raise ValueError("Lock")
    rows = read(run.OUTPUT)
    maps = read(OUT / "other-buildings.json")
    evidence = challenge(rows)
    if maps["parent"] != digest(run.LOCK) or maps["implementation"] != digest(
        Path(mapped.maps.__file__)
    ):
        raise ValueError("Incorrect exclusions")
    for a in rows:
        if a["accepted"] and "site" in a:
            peer = maps["results"][a["code"]]
            if not peer["beforeMap"]:
                raise ValueError("Wrong drawing")
            a["accepted"] = peer["allowed"]
    groups = judge.judge(rows)
    hold = []
    scores = {}
    for k, values in groups.items():
        stats = summary(values)
        issues = []
        changes = []
        for row in values:
            a = row["values"]["input"]
            b = row["values"]["trial"]
            if (
                b["falseAdd"]
                or a["iou"] > b["iou"]
                or a["maxM"] <= LIMIT < b["maxM"]
                or row["lower"] > 0.01
            ):
                issues.append(row["code"])
            if row["changed"]:
                changes.append(row["code"])
        if issues:
            hold.append(k)
        scores[k] = dict(scores=stats, issues=issues, changes=changes)
        print(k, stats["trial"], "drew", len(changes), "issues", issues)
    cases = {r["number"]: r["code"] for r in read(PRIOR / "extent.json")["audit"]}
    if any(a["code"] in {cases[227], cases[238]} and a["accepted"] for a in rows):
        raise ValueError("Protected change")
    save(
        OUT / "audit.json",
        dict(
            hold=hold,
            scores=scores,
            independent=evidence,
            lock=digest(run.LOCK),
            inputs={
                n: digest(OUT / n)
                for n in (
                    "second-report.json",
                    "other-buildings.json",
                    "independent.json",
                    "report.json",
                )
            },
            audit=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()

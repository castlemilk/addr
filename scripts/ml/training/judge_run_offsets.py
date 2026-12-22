"""Grade the unchanged final and alternative predictions on fixed cohorts after the lock."""

from collections import defaultdict

from shapely import Polygon
from shapely.affinity import translate

from . import judge_roof_context as judge
from . import predict_run_offsets as pred
from .reserve_run_offsets import CACHE, OUT, PRIOR, WORK, digest, read, seal

ITEMS = WORK / "items.json"
REPORT = OUT / "comparison.json"


def evaluate(answers, rows, baseline, synthetic):
    records = {}
    groups = defaultdict(list)
    targets = read(PRIOR / "reach.json")["cases"]
    for k, r in rows.items():
        a = answers[k]
        g = r["g"]
        source = r["source"]
        old = baseline.get(k)
        group = old["group"] if old else "archive" if source.startswith("A") else "held"
        truth = old["truth"] if old else synthetic[k]["target"]
        title = (
            old["title"]
            if old
            else source + " · " + synthetic[k]["scope"] + " · " + synthetic[k]["mode"]
        )
        if old and old["drawings"]["final"] != r["start"]:
            raise ValueError(k)
        near = [translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in r["peers"]]
        drawings = dict(before=r["start"])
        for n, i in a["picks"].items():
            drawings[n] = r["start"] if i is None else r["choices"][i]["shape"]
        if drawings["final"] != a["final"]:
            raise ValueError("Unscored output")
        values = judge.prior.score(drawings, truth, g, near)
        if old:
            for name in ("maxM", "iou", "missing", "extra"):
                if old["values"]["final"][name] != values["before"][name]:
                    raise ValueError((k, name))
        trials = []
        p = Polygon(*r["start"])
        y = Polygon(*truth)
        for i, o in enumerate(r["choices"]):
            t = judge.prior.measure(p, Polygon(*o["shape"]), y, g)
            trials.append(dict(index=i, kind=o["kind"], score=o["score"], blocked=o["block"], **t))
        obj = dict(
            group=group,
            source=source,
            title=title,
            truth=truth,
            values=values,
            drawings=drawings,
            reason=a["reason"],
            picks=a["picks"],
            trials=trials,
        )
        groups[group].append(obj)
        if k in targets:
            groups["target"].append(obj)
            if targets[k]["move"] in ("both", "inward", "outward"):
                groups["remaining"].append(obj)
                groups[targets[k]["move"]].append(obj)
        if old and old["alt"]:
            obj["alt"] = old["alt"]
            obj["alternate"] = judge.prior.score(drawings, old["alt"], g, near)
            groups[group + "_alt"].append(dict(values=obj["alternate"]))
        if not old:
            m = synthetic[k]["mode"]
            obj.update(mode=m, level=synthetic[k]["scope"])
            groups[m].append(obj)
            groups[group + "_" + ("intact" if m == "intact" else "damaged")].append(obj)
            if m != "intact":
                groups["damaged"].append(obj)
        else:
            groups["real"].append(obj)
        records[k] = obj
    metrics = {name: judge.summarize(group) for name, group in groups.items()}
    assert [
        metrics[n]["before"]["n"]
        for n in ["real", "edited", "accepted", "target", "both", "remaining"]
    ] == [236, 56, 134, 27, 12, 26]
    return records, metrics


def main():
    if read(pred.LOCK)["files"] != pred.signature():
        raise ValueError("Drift")
    rec, metrics = evaluate(
        read(pred.PRED),
        read(pred.engine.OFFERS)["rows"],
        read(CACHE / "canopy-items.json"),
        read(pred.engine.challenge.SYNTH),
    )
    seal(ITEMS, rec)
    seal(
        REPORT,
        dict(lock=digest(pred.LOCK), items=digest(ITEMS), judge=digest(__file__), stats=metrics),
    )
    for name in [
        "target",
        "edited",
        "accepted",
        "challenge",
        "previous",
        "external",
        "damaged",
        "intact",
    ]:
        a = metrics[name]["final"]
        print(
            name,
            a["misses"],
            a["gained"],
            a["lost"],
            a["falseAdd"],
            a["falseCut"],
            a["iou"],
            a["changed"],
        )


if __name__ == "__main__":
    main()

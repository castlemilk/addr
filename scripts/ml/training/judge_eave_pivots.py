"""Score frozen drawings against the parent references and inspect unselected options."""

import pickle
from collections import Counter, defaultdict

from shapely import Polygon
from shapely.affinity import translate

from . import judge_level_contours as judge
from . import predict_eave_pivots as frozen
from .packet_eave_pivots import GOLD
from .reserve_eave_pivots import INPUT, OUT, WORK, base, digest, read, seal

ITEMS = WORK / "review.json"
RESULT = OUT / "results.json"


def grade(row, choice, offers, ref, allrows):
    g = row["g"]
    drawings = {"before": row["start"]}
    for stage, i in choice["picks"].items():
        drawings[stage] = row["start"] if i is None else offers[i]["shape"]
    assert drawings["final"] == choice["final"]
    y = Polygon(*ref["truth"])
    p = Polygon(*row["start"])
    options = [
        dict(
            index=j,
            kind=o["kind"],
            gap=round(Polygon(*o["shape"]).hausdorff_distance(y) * g, 4),
            block=o["block"],
            score=choice["scores"][j][0],
        )
        for j, o in enumerate(offers)
    ]
    best = min(options, key=lambda v: v["gap"], default=None)
    drawings["diagnostic"] = (
        row["start"]
        if best is None or best["gap"] >= round(p.hausdorff_distance(y) * g, 4)
        else offers[best["index"]]["shape"]
    )
    near = [translate(Polygon(*allrows[j]["start"]), dx, dy) for j, dx, dy in row["peers"]]
    values = judge.score(drawings, ref["truth"], g, near)
    if "values" in ref:
        for field in ("iou", "missing", "extra", "maxM"):
            assert values["before"][field] == ref["values"]["final"][field]
    step = "passed"
    if values["before"]["maxM"] > 0.35:
        if values["final"]["maxM"] <= 0.35:
            step = "new pass"
        elif values["diagnostic"]["maxM"] > 0.35:
            step = "no passing option"
        elif values["learned"]["maxM"] > 0.35:
            step = "rank"
        else:
            step = choice["reason"]
    z = dict(
        group=ref["group"],
        source=row["source"],
        title=ref["title"],
        truth=ref["truth"],
        reason=choice["reason"],
        picks=choice["picks"],
        values=values,
        drawings=drawings,
        firstFailure=step,
        closest=best,
        passes=[o for o in options if o["gap"] <= 0.35],
        count=len(options),
    )
    if ref.get("alt"):
        z.update(alt=ref["alt"], alternate=judge.score(drawings, ref["alt"], g, near))
    if "mode" in ref:
        z["mode"] = ref["mode"]
    return z


def main():
    frozen.check()
    if frozen.signatures() != read(frozen.LOCK)["files"]:
        raise ValueError("Unlocked predictions")
    output = read(frozen.PRED)
    rows = read(INPUT)["rows"] | read(frozen.proposal.EXTRA)
    bank = pickle.loads(frozen.proposal.BANK.read_bytes())
    labels = read(base.WORK / "review.json")
    target = read(base.PRIOR / "reach.json")["cases"]
    for k, v in read(GOLD).items():
        labels[k] = dict(
            title=rows[k]["source"] + " · " + v["scope"] + " · " + v["mode"],
            group="new",
            truth=v["target"],
            mode=v["mode"],
        )
    assert rows.keys() == output.keys() == bank.keys() == labels.keys()
    groups = defaultdict(list)
    records = {}
    for k, v in rows.items():
        z = grade(v, output[k], bank[k], labels[k], rows)
        records[k] = z
        group = z["group"]
        groups[group].append(z)
        if group in ("edited", "accepted"):
            groups["local"].append(z)
        if k in target:
            groups["target"].append(z)
        if "alternate" in z:
            groups[group + "_photo"].append(dict(values=z["alternate"]))
        if "mode" in z:
            if group == "new":
                groups["new_" + z["mode"]].append(z)
            else:
                groups["prior_" + ("clean" if z["mode"] == "intact" else "damage")].append(z)
    stats = {k: judge.summarize(v) for k, v in groups.items()}
    seal(ITEMS, records)
    failures = {
        g: dict(Counter(r["firstFailure"] for r in groups[g])) for g in ("edited", "new", "target")
    }
    changed = [k for k, v in records.items() if v["values"]["final"]["changed"]]
    seal(
        RESULT,
        dict(
            stats=stats,
            lock=digest(frozen.LOCK),
            items=digest(ITEMS),
            changed=changed,
            failures=failures,
            judge=digest(__file__),
        ),
    )
    print(failures)
    for k in ("edited", "accepted", "new", "prior_damage", "prior_clean"):
        print(
            k,
            [
                (s, z["misses"], z["falseAdd"], z["falseCut"], z["changed"], round(z["iou"], 5))
                for s, z in stats[k].items()
                if s in ("before", "learned", "final", "diagnostic")
            ],
        )
    print([k for k in changed if k.isdigit()])


if __name__ == "__main__":
    main()

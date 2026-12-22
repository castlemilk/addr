"""Compare locked outputs in unchanged survey coordinates, with intact twins."""

from shapely import Polygon

from . import freeze_eave_fascia as run
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_eave_fascia import CHECK, OUT, REPLAY, WORK

REPORT = OUT / "comparison.json"
SCORES = WORK / "scores.json"
metric = run.parent.judge.prior


def score(x, truth, group):
    r = x["input"]
    a = x["decision"]
    rings = dict(
        first=r["after"],
        strict=run.parent.apply(r)["after"],
        corners=r["after"] if a.get("cornerOnly") else r["before"],
        after=x["ring"],
    )
    if (a["action"] == "draw") != (rings["after"] != r["before"]):
        raise ValueError("Lost action")
    if not a.get("corners") and a["action"] == "draw":
        raise ValueError("Missing evidence")
    val = {k: metric.local(dict(r, after=q), truth)["values"]["after"] for k, q in rings.items()}
    return dict(
        code=r["code"],
        values=val,
        group=group,
        route=a["action"],
        frame=r["frame"],
        changed=val["after"]["cut"] > 0,
    )


def summary(rows):
    values = run.parent.judge.prior.summary(rows)
    for k, v in values.items():
        allv = [r["values"][k] for r in rows]
        v.update(
            falseCut=sum(m["falseCut"] for m in allv),
            cuts=sum(m["cut"] > 0 for m in allv),
            lostArea=round(sum(m["removed"] for m in allv), 3),
        )
    return values


def judge():
    if read(run.LOCK) != run.signature():
        raise ValueError("Signature mismatch")
    data = read(run.PRED)
    local = []
    for x, (_, y, v) in zip(data["local"], archive.prior.score.local_targets(), strict=True):
        if x["input"]["code"] != v["code"]:
            raise ValueError("Wrong reference")
        local.append(score(x, y, v["group"]))
    results = {k: summary([r for r in local if r["group"] == k]) for k in ("edited", "accepted")}
    scores = dict(local=local)
    for k in (*REPLAY, *CHECK):
        rows = data[k]
        pairs = []
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            p, q = a["input"], b["input"]
            if (
                p["code"] != q["code"]
                or p["sha"] != q["sha"]
                or p["kind"] != "intact"
                or q["kind"] != "simulated"
            ):
                raise ValueError("Wrong twin")
            for r in [a, b]:
                pairs.append(score(r, Polygon(p["before"]), r["input"]["kind"]))
        scores[k] = pairs
    for k, keys in [("replay", REPLAY), ("reserved", CHECK)]:
        for tag in ["intact", "simulated"]:
            results[k + "-" + tag] = summary(
                [r for cohort in keys for r in scores[cohort] if r["group"] == tag]
            )
    save(SCORES, scores)
    save(
        REPORT,
        dict(
            lock=digest(run.LOCK),
            scores=digest(SCORES),
            summary=results,
            counts={k: len(v) for k, v in scores.items()},
        ),
    )
    for k, v in results.items():
        print(
            k,
            [
                (name, m["misses"], m["falseCut"], m["falseAdd"], m["iou"])
                for name, m in v.items()
            ],
        )


if __name__ == "__main__":
    judge()

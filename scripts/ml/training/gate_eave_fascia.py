"""Reapply the parent registration safeguard to the new offset before emitting a cut."""

from pathlib import Path

from . import replay_eave_fascia as replay
from .collect_eave_shadow_join import digest, read, save
from .reserve_eave_fascia import CHECK, OUT, REPLAY, WORK

PRED = WORK / "final.json"
LOCK = OUT / "final-lock.json"
REPORT = OUT / "results.json"


def safe(vote):
    if vote.get("action") != "draw" or "quality" not in vote:
        return False
    margin, spread = vote["quality"]
    return margin > 0.035 and spread < 0.60


def final(r, x):
    if r["code"] != x["input"]["code"]:
        raise ValueError("Wrong candidate")
    use = r["draw"] and safe(r["vote"])
    if use and r["ring"] != x["input"]["after"]:
        raise ValueError("Changed ring")
    return dict(
        code=r["code"],
        action="draw" if use else "review" if r["review"] or r["draw"] else "keep",
        ring=r["ring"] if use else x["input"]["before"],
    )


def signature():
    if read(replay.LOCK) != replay.signature():
        raise ValueError("Trial changed")
    return {
        str(p): digest(p)
        for p in [Path(__file__), PRED, replay.LOCK, replay.REPORT, replay.SCORES]
    }


def freeze():
    rows = read(replay.run.PRED)
    result = {
        k: [final(r, x) for r, x in zip(group, rows[k], strict=True)]
        for k, group in read(replay.PRED).items()
    }
    save(PRED, result)
    save(LOCK, signature())
    print(digest(LOCK))


def assess():
    if read(LOCK) != signature():
        raise ValueError("Prediction drift")
    before = read(replay.SCORES)
    if digest(replay.SCORES) != read(replay.REPORT)["scores"]:
        raise ValueError("Wrong scores")
    prev = read(replay.run.PRED)
    final = read(PRED)
    groups = {}
    for k, items in final.items():
        rows = []
        if k == "local":
            answers = [(m["code"], y) for _, y, m in replay.archive.prior.score.local_targets()]
        else:
            answers = [
                (x["input"]["code"], replay.Polygon(x["input"]["before"]))
                for x in prev[k][::2]
                for _ in range(2)
            ]
        for a, b, x, (ident, y) in zip(items, before[k], prev[k], answers, strict=True):
            if a["code"] != b["code"] or ident != b["code"]:
                raise ValueError("Invalid join")
            record = x["input"]
            vals = replay.earlier.metric.local(dict(record, after=a["ring"]), y)["values"]
            rows.append(
                dict(
                    code=ident,
                    group=b["group"],
                    action=a["action"],
                    values=dict(
                        strict=b["values"]["strict"],
                        unguarded=b["values"]["after"],
                        after=vals["after"],
                    ),
                )
            )
        groups[k] = rows
    metrics = {}
    for name, keys, tags in [
        ("local", ["local"], ("edited", "accepted")),
        ("replay", REPLAY, ("intact", "simulated")),
        ("extended", CHECK, ("intact", "simulated")),
    ]:
        for tag in tags:
            rows = [r for k in keys for r in groups[k] if r["group"] == tag]
            v = replay.earlier.summary(rows)
            changed = [
                r["code"]
                for r in rows
                if r["values"]["strict"]["cut"] != r["values"]["after"]["cut"]
            ]
            repairs = [
                r["code"]
                for r in rows
                if r["values"]["strict"]["maxM"] > 0.35 >= r["values"]["after"]["maxM"]
            ]
            losses = [
                r["code"]
                for r in rows
                if r["values"]["after"]["maxM"] > 0.35 >= r["values"]["strict"]["maxM"]
            ]
            v.update(
                changed=changed,
                gained=repairs,
                lost=losses,
                review=[r["code"] for r in rows if r["action"] == "review"],
            )
            metrics[name + "-" + tag] = v
            print(
                name,
                tag,
                v["after"]["misses"],
                v["after"]["falseCut"],
                v["after"]["iou"],
                len(repairs),
                len(losses),
            )
    save(WORK / "final-scores.json", groups)
    save(
        REPORT,
        dict(lock=digest(LOCK), details=digest(WORK / "final-scores.json"), metrics=metrics),
    )


if __name__ == "__main__":
    freeze()
    assess()

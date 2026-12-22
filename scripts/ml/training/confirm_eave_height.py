"""Conservative review routing after the initial trial. Never move the full projection."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from . import assess_eave_height as assess
from . import freeze_eave_height as first
from . import reserve_eave_ownership as history
from . import score_eave_height as score
from .reserve_eave_height import GROUPS, HOLD, OUT, WORK, digest, prior, read, save

PRED = WORK / "confirmation.json"
LOCK = OUT / "confirmation-lock.json"
LOCAL = OUT / "confirmed-local.json"
MAP = history.WORK / "peers.json"


def sources():
    items = history.foreign()
    ids = [[r["id"], r["tile"], r["image"]["sha256"]] for r in items]
    if (
        ids != read(history.SPLIT)["cases"]
        or digest(MAP) != read(history.OUT / "map-inputs.json")["sha"]
    ):
        raise ValueError("Changed city roster or neighbours")
    previous = [
        *read(HOLD)["groups"].values(),
        *prior.roster().values(),
        *[read(v.MANIFEST)["cases"] for v in GROUPS.values()],
    ]
    for j in range(3):
        values = {entry[j] for entry in ids}
        if values.intersection({e[j] for batch in previous for e in batch}) or (
            j != 1 and len(values) != len(items)
        ):
            raise ValueError("Group exposure")
    return items


def decide(old, new):
    if old.get("status") == "split":
        if new.get("route") == "dark" and new["repeat"] < 0.55 and new["cover"] == old["cover"]:
            return dict(route="dark review")
        return dict(route="split", proposed=old["proposed"], cover=old["cover"])
    if new.get("route") != "split":
        return new
    if (
        new["base"] >= 0.90
        and new["score"] >= 0.80
        and new["step"] >= 0.70
        and new["weak"] >= 0.50
        and new["repeat"] >= 0.70
        and new["rim"] >= 0.50
    ):
        return new
    return dict(route="unconfirmed")


def assign(r):
    return {**r, "after": decide(r["before"], r["after"])}


def check_strip(row):
    if row["route"] == "bounded run" and row["detail"]["inside"] < 0.66:
        item = deepcopy(row)
        item["route"] = "weak continuation"
        item.pop("full")
        item.pop("detail")
        return item
    return row


def local():
    for r, x in zip(read(first.LOCAL), read(prior.OUTPUT), strict=True):
        if r["code"] != x["code"]:
            raise ValueError("Wrong order")
        v = check_strip(r)
        if v != r:
            raise ValueError("Must repeat level selection after withholding a local extension")
        yield {**v, "levels": decide(x.get("layers", {}), v["levels"])}


def proc(job):
    x, peers = job
    return first.batch.task((x, None)), first.strip((x, peers))


def signature():
    if first.signature() != read(first.LOCK):
        raise ValueError("Broken first run")
    paths = [
        Path(__file__),
        Path(__file__).with_name("judge_eave_height.py"),
        Path(assess.__file__),
        first.LOCK,
        first.batch.LOCK,
        score.REPORT,
        assess.REPORT,
        history.SPLIT,
        history.LOCAL / "cities.json",
        MAP,
        LOCAL,
        PRED,
    ]
    return {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in paths}


def main():
    xs = sources()
    peers = read(MAP)
    save(LOCAL, list(local()))
    with ProcessPoolExecutor(4, initializer=first.rank.init) as pool:
        rows = list(pool.map(proc, ((x, peers[x["id"]]) for x in xs), chunksize=12))
    levels = read(first.batch.FORECAST)
    levels["cities"] = [row for row, _ in rows]
    strips = read(first.CASES)
    strips["cities"] = [v for _, items in rows for v in items]
    save(
        PRED,
        dict(
            levels={k: [assign(r) for r in s] for k, s in levels.items()},
            strips={k: [check_strip(r) for r in s] for k, s in strips.items()},
            initial=levels["cities"],
            initialStrips=strips["cities"],
        ),
    )
    save(LOCK, signature())
    print("Locked", len(xs), digest(LOCK))


if __name__ == "__main__":
    main()

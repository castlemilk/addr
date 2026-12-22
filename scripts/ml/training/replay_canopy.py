"""Backtest on the same roofs, using prior model outputs as the baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.affinity import translate

from ..roof_canopy import complete
from ..roof_level_support import segments
from . import replay_corner_completion as base
from .train_canopy import EARLIER, OUT, WORK, digest, read, roster, weights, write


def start():
    global pipeline
    cv2.setNumThreads(1)
    pipeline = (base.weights(), weights())


def compare(roof, rgb, g, lines):
    return complete(roof, rgb, g, lines, pipeline)


def replay_one(row):
    return base.test_case(row, compare)


def varied_one(row):
    return base.varying_cuts(row, compare)


def run_groups(fn):
    base.splits()
    with ProcessPoolExecutor(4, initializer=start) as pool:
        for name in base.GROUPS[2:]:
            yield (
                name,
                [r for r in pool.map(fn, (row for _, row in roster(name)), chunksize=12) if r],
            )


def benchmark():
    prior = read(EARLIER / "benchmark.json")
    if prior["trials"] != digest(EARLIER / "trials.json") or prior["model"] != digest(
        EARLIER / "model.json"
    ):
        raise ValueError("Source run changed")
    groups = {}
    trials = []
    views = []
    for name, rows in run_groups(replay_one):
        changes = [c for row in rows for c in row["intact"]]
        part = [t for row in rows for t in row["trials"]]
        if len(rows) != prior["groups"][name]["roofs"]:
            raise ValueError("Different roofs")
        groups[name] = dict(
            roofs=len(rows),
            setbacks=sum(r["setbacks"] for r in rows),
            changed=changes,
            stats=base.summary(part),
        )
        print(name, len(changes), groups[name]["stats"]["after"])
        views.extend(z for row in rows for z in row["pictures"])
        trials.extend(part)
    for t, p in zip(trials, read(EARLIER / "trials.json"), strict=True):
        if (t["id"], t["vertex"], t["before"], t["cover"]) != (
            p["id"],
            p["vertex"],
            p["after"],
            p["cover"],
        ):
            raise ValueError("Changed trial")
    stats = {
        name: base.summary([t for t in trials if t["cover"] >= level])
        for name, level in (("all", 0), ("leafy", 0.3), ("dense", 0.6))
    }
    print(stats)
    write(OUT / "trials.json", trials)
    write(WORK / "pictures.json", views)
    write(
        OUT / "benchmark.json",
        dict(
            groups=groups,
            stats=stats,
            trials=digest(OUT / "trials.json"),
            earlier=digest(EARLIER / "benchmark.json"),
            model=digest(OUT / "model.json"),
        ),
    )


def stress():
    trials = [t for _, rows in run_groups(varied_one) for row in rows for t in row]
    stats = {
        kind: base.summary([t for t in trials if t["kind"] == kind])
        for kind in ("step", "diagonal")
    }
    for key, v in stats.items():
        if v["before"] != read(EARLIER / "stress.json")["stats"][key]["after"]:
            raise ValueError("Changed stress baseline")
    print(stats)
    write(
        OUT / "stress.json",
        dict(
            stats=stats,
            model=digest(OUT / "model.json"),
            errors=[r for r in trials if r["after"]["extra"] >= 0.01],
        ),
    )


def predict():
    start()
    ids = base.splits()
    archived = read(base.ASSOCIATION / "predictions.json")
    prior = read(EARLIER / "predictions.json")
    source = read(base.PREV / "predictions.json")
    if (
        prior["base"] != digest(base.BASE / "predictions.json")
        or read(base.BASE / "predictions.json")["base"]
        != digest(base.ASSOCIATION / "predictions.json")
        or archived["source"] != digest(base.PREV / "predictions.json")
    ):
        raise ValueError("Changed inputs")
    now = {}
    for k, row in archived["rows"].items():
        f = source["rows"][k]
        path = base.PREV / f["frame"]["src"]
        if k in ids or digest(path) != row["source"] or f["frame"]["offset"] != row["origin"]:
            raise ValueError("Changed local frame")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        offset = row["origin"]
        p = translate(base.polygon(row["footprint"]), *offset)
        old, new = compare(p, rgb, f["g"], segments(rgb, f["g"]))
        for patch in new:
            patch["ring"] = (np.asarray(patch["ring"]) - offset).tolist()
            patch["inferred"] = (np.asarray(patch["inferred"]) - offset).tolist()
            if "end" in patch:
                patch["end"] = (np.asarray(patch["end"]) - offset).tolist()
        if old != prior["changes"].get(k, {}).get("patches", []):
            raise ValueError("Changed baseline patch")
        if new:
            now[k] = dict(patches=new, photo=row["source"])
    write(
        OUT / "predictions.json",
        dict(
            changes=now,
            rows=len(archived["rows"]),
            base=digest(EARLIER / "predictions.json"),
            model=digest(OUT / "model.json"),
        ),
    )
    print("Additional patches", list(set(now) - set(prior["changes"])))


def score():
    base.score(OUT, EARLIER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"predict": predict, "score": score, "benchmark": benchmark, "stress": stress}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()

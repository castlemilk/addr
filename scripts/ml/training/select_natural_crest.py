"""Select conservative geometry and duplicate thresholds on separate development roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import natural_crest as geom
from .. import natural_crest_model as model
from . import learn_natural_crest as learn

roofs, OUT, WORK, old = learn.roofs, learn.OUT, learn.WORK, learn.old


def candidates(job):
    role, row, b = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(role, row)
    if (
        row["id"] != b["id"]
        or abs(g - b["g"]) > 1e-7
        or old.roofs.source.vectors.chip(role, row) != b["chip"]
    ):
        raise ValueError("Drawing and original aerial do not correspond")
    frame = geom.Frame(im, roof, g)
    items = {}
    for i, line in enumerate(b["lines"]):
        if line["kind"] == "ridge" and (q := frame.propose(b["lines"], i)) is not None:
            items[i] = q
    return items


def dev_inputs():
    baseline = {r["id"]: r for r in old.corpus.records(WORK / "dev-baseline.jsonl")}
    return [(roofs.ROLE, r, baseline[r["id"]]) for r in roofs.photos("dev")]


def extract(job):
    _, r, _ = job
    items = candidates(job)
    dest = WORK / "development" / f"{r['id']}.npz"
    np.savez_compressed(
        dest,
        **{
            f"{slot}_{name}": v
            for slot, data in items.items()
            for name, v in zip("pcx", data, strict=True)
        },
    )


def warm():
    (WORK / "development").mkdir(exist_ok=True, parents=True)
    jobs = dev_inputs()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(extract, jobs, chunksize=2))
    old.corpus.save(
        WORK / "development.json",
        dict(
            geometry=model.sha(Path(geom.__file__)), drawing=model.sha(WORK / "dev-baseline.jsonl")
        ),
    )
    print("Development photographs prepared", len(jobs), flush=True)


def rules():
    # A range from permissive to conservative across three independent decisions.
    return [
        dict(
            axis=a,
            quality=b,
            gain=g,
            registeredGain=max(0.14, g + 0.05),
            recheck=0.30,
            overlap=0.65,
            duplicateWidth=d,
            nearbyWidth=w,
            weakAxis=0.43,
        )
        for a, b in ((0.38, 0.39), (0.55, 0.52), (0.70, 0.63))
        for g in (0.018, 0.06, 0.12)
        for d, w in ((0.40, 0.95), (0.67, 1.80))
    ]


def evaluate_dev(job):
    (role, r, base), marks = job
    cv2.setNumThreads(1)
    with np.load(WORK / "development" / f"{r['id']}.npz", allow_pickle=False) as pack:
        obs = {}
        for k in pack.files:
            if not k.endswith("_x"):
                continue
            i = int(k[:-2])
            x = pack[k]
            obs[i] = model.prepare(pack[f"{i}_p"], pack[f"{i}_c"], *model.score(x))
    # Identical decisions from different policies are only graded once per roof.
    scored = {}
    totals = []
    for rule in rules():
        chosen, removed = model.choose(base["lines"], obs, rule)
        key = tuple((i, j) for i, j in sorted(chosen.items()) if i not in removed)
        if key not in scored:
            guesses = [
                dict(kind="ridge", points=(obs[i]["p"][j] / base["g"]).tolist()) for i, j in key
            ]
            guesses.extend(
                q for i, q in enumerate(base["lines"]) if q["kind"] == "ridge" and i not in obs
            )
            refs = {k: [] for k in ("ridge", "hip", "valley")}
            refs["ridge"] = [(geom.base.path(m) * base["g"]).tolist() for m in marks]
            typed = old.earlier.ends.moves.first.judge.scored(refs, guesses, base["g"])
            scored[key] = typed["ridge"]
        totals.append(scored[key])
    return totals


def calibrate():
    if old.read(WORK / "development.json") != {
        "geometry": model.sha(Path(geom.__file__)),
        "drawing": model.sha(WORK / "dev-baseline.jsonl"),
    }:
        raise ValueError("Development features differ from fitted features")
    marks = learn.references("dev")
    jobs = [(job, marks[job[1]["id"]]) for job in dev_inputs()]
    with ProcessPoolExecutor(6) as pool:
        measurements = list(pool.map(evaluate_dev, jobs, chunksize=2))
    ledger = []
    for idx, rule in enumerate(rules()):
        metric = roofs.parent.roofs.parent.accumulated([row[idx] for row in measurements])
        v = metric
        # Reward matched marks, one physical line, complete coverage and fewer unsupported metres.
        utility = (
            2.5 * v["matched"]
            - 0.8 * v["false"]
            + 0.24 * v["coveredM"]
            - 0.15 * v["unsupportedM"]
            + 0.3 * v["full"]
        )
        ledger.append(dict(rule=rule, metrics=metric, utility=round(utility, 6)))
    winner = max(ledger, key=lambda d: d["utility"])
    old.corpus.save(
        OUT / "policy.json",
        dict(
            training=model.sha(OUT / "training.json"),
            selector=model.sha(Path(model.__file__)),
            calibrator=model.sha(Path(__file__)),
            developmentRoofs=len(jobs),
            developmentDrawings=model.sha(WORK / "dev-baseline.jsonl"),
            rule=winner["rule"],
            development=ledger,
        ),
    )
    print("Selected policy on development only", winner, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("warm", "calibrate"))
    a = p.parse_args()
    {"warm": warm, "calibrate": calibrate}[a.stage]()

"""Extend the frozen check to every remaining qualifying tile at the two sites."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import check_section_planes as trial
from . import reserve_section_check as allocation
from .check_section_planes import ROOT, digest, read, write
from .reserve_contact_check import prev

OUT = trial.OUT / "remaining"
NAME = "sectionRest"


def reserve():
    dest = OUT / "allocation.json"
    if not dest.exists():
        plan = read(prev.WORK / "plan.json")
        used = set(plan["tiles"]) | set(plan["oldTiles"])
        training = np.array([k.split("-") for k in used], int)
        used.update(f.name[:9] for f in ROOT.glob("*-inputs.json"))
        chosen = []
        for town in sorted(allocation.first.SITES):
            for f in sorted((ROOT / town).glob("*.roofs.json")):
                t = f.name[:9]
                if (
                    t in used
                    or np.linalg.norm(training - np.array(t.split("-"), int), axis=1).min() < 5
                ):
                    continue
                if len(read(f)) >= 40:
                    chosen.append([town, t])
                    used.add(t)
        if not chosen:
            raise ValueError("No remaining sheets")
        write(dest, {NAME: chosen})
    with patch.multiple(
        allocation.first.previous, NAME=NAME, OUT=OUT, SITES=allocation.first.SITES
    ):
        allocation.first.previous.reserve()
    from concurrent.futures import ProcessPoolExecutor

    with (
        patch.multiple(allocation, NAME=NAME, OUT=OUT),
        allocation.active(NAME),
        ProcessPoolExecutor(3) as pool,
    ):
        print(NAME, sum(pool.map(trial.bank.collect, trial.data.jobs(NAME))))


def freeze():
    if (OUT / "locked.json").exists():
        raise ValueError("Already scored")
    trial.verify()
    base, weights, threshold = trial.model.roles.load()
    fit = read(trial.first.OUT / "fit.json")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    for group in trial.GROUPS:
        with trial.active(group):
            trial.first.check_split(trial.prior.old.data.load(group), seen)
    source = digest(trial.OUT / "locked.json")
    with (
        patch.multiple(allocation, NAME=NAME, OUT=OUT),
        patch.multiple(trial, NAME=NAME, OUT=OUT, GROUPS=(NAME,)),
    ):
        trial.draw(NAME, weights, threshold, base, seen)
        write(
            OUT / "locked.json",
            dict(confirmation=source, driver=digest(Path(__file__)), state=trial.seal()),
        )


def verify():
    trial.verify()
    stamp = read(OUT / "locked.json")
    if stamp["confirmation"] != digest(trial.OUT / "locked.json") or stamp["driver"] != digest(
        Path(__file__)
    ):
        raise ValueError("Changed confirmation cohort")
    with (
        patch.multiple(allocation, NAME=NAME, OUT=OUT),
        patch.multiple(trial, NAME=NAME, OUT=OUT, GROUPS=(NAME,)),
    ):
        if trial.seal() != stamp["state"]:
            raise ValueError("Changed input or prediction")


def score():
    verify()
    with patch.multiple(allocation, NAME=NAME, OUT=OUT), patch.multiple(trial, NAME=NAME, OUT=OUT):
        rows = trial.evaluate(NAME)
    test = trial.evaluate(trial.NAME)
    report = {}
    for group, subset in [("remaining", rows), ("allNew", test + rows)]:
        e = {k: trial.summarise(subset, k, trial.MODES) for k in ["level", "intact"]}
        report[group] = e
        print(group, e["level"]["n"], e["intact"]["n"])
        for mode in trial.MODES:
            s = e["level"][mode]
            s["skipped"] = sum(r["viable"] and not r[mode]["recovered"] for r in subset)
            s["noCandidate"] = sum(
                r["kind"] == "level" and not r[mode]["recovered"] and not r["candidate"]
                for r in subset
            )
            print(
                mode,
                s["misses"],
                s["false"],
                e["intact"][mode]["false"],
                round(100 * s["iou"], 3),
                round(s["matchedM2"], 2),
                round(s["excessM2"], 2),
                s["noCandidate"],
                s["skipped"],
            )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        writer = trial.csv.writer(f)
        cols = "group index tile uid kind candidate viable question".split()
        detail = [(m, k) for m in trial.MODES for k in rows[0][m]]
        writer.writerow(cols + [m + "_" + k for m, k in detail])
        writer.writerows([r[k] for k in cols] + [r[m][k] for m, k in detail] for r in rows)


if __name__ == "__main__":
    action = {"reserve": reserve, "freeze": freeze, "score": score}
    action[sys.argv[1]]()

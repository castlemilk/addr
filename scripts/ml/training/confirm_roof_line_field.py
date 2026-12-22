"""Set the confirmation budget on calibration roofs and freeze the second geographic test."""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .. import confirmed_roof_lines as checked
from .. import roof_line_field as field
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..shadow_valleys import low_light
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .roof_line_field_data import OUT, WORK
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write

GROUPS = ("line-basel-confirm", "line-uster-confirm", "line-baden-confirm")


def observation(job):
    group, row = job
    import cv2

    cv2.setNumThreads(1)
    folder = aerial.WORK / group
    uid, g = row["id"], row["g"]
    im, views = aerial.photographs(folder, row)
    b = read(WORK / "before" / group / (uid + ".json"))
    capture = folder / "graphs" / (uid + ".json")
    assert digest(capture) == b["eave"] and b["photo"] == row["photo"]
    roof = shell(read(capture))
    auto = field.additions(im, roof, g, b["lines"])
    other = []
    if views and auto:
        field.additions(views[0], roof, g, b["lines"], audit=other)
    return uid, dict(
        options=checked.evidence(roof, g, b["lines"], auto, other),
        photo=row["photo"],
        paired=bool(views),
        eave=b["eave"],
        dark=low_light(im, roof, g),
    )


def calibrate():
    jobs = bench.jobs(["calibrate"])
    options = dict(bench.parallel(observation, jobs))
    answers = read(aerial.WORK / "calibrate/answers.json")
    levels = [
        0.50,
        0.65,
        0.78,
        0.85,
        0.90,
        0.94,
        0.96,
        0.97,
        0.98,
        0.985,
        0.99,
        0.993,
        0.995,
        0.998,
        1.01,
    ]
    totals = {k: np.zeros((len(levels), len(levels), 2), int) for k in field.KINDS}
    for _, r in jobs:
        uid, g = r["id"], r["g"]
        ref = bench.truth(r, answers[uid])
        base = read(WORK / "before/calibrate" / (uid + ".json"))["lines"]
        for k in field.KINDS:
            prior = [
                (np.asarray(line["points"]) * g).tolist() for line in base if line["kind"] == k
            ]
            n = len(line_match_pairs(ref[k], prior))
            obs = [v for v in options[uid]["options"] if v["kind"] == k]
            seen = {}
            for i, a in enumerate(levels):
                for j, p in enumerate(levels):
                    keep = tuple(
                        ix
                        for ix, v in enumerate(obs)
                        if v["anchorScore"] >= a or v["pairedScore"] >= p
                    )
                    if keep not in seen:
                        extra = [(np.asarray(obs[ix]["points"]) * g).tolist() for ix in keep]
                        m = len(line_match_pairs(ref[k], prior + extra)) - n
                        seen[keep] = [m, len(keep) - m]
                    totals[k][i, j] += seen[keep]
    thresholds = {}
    counts = {}
    for k in field.KINDS:
        tp, fp = totals[k].transpose(2, 0, 1)
        # In ties prefer fewer false lines and stricter one-capture evidence.
        allowed = (tp >= fp) & (fp <= 5)
        idx = max(
            ((i, j) for i, j in zip(*np.nonzero(allowed), strict=True)),
            key=lambda ij: (tp[ij], -fp[ij], levels[ij[0]], levels[ij[1]]),
        )
        i, j = idx
        thresholds[k] = dict(anchor=levels[i], paired=levels[j])
        counts[k] = dict(matches=int(tp[idx]), false=int(fp[idx]))
    write(
        OUT / "confirmation-calibration.json",
        dict(roofs=len(jobs), counts=counts, thresholds=thresholds),
    )
    write(
        checked.CARD,
        dict(
            version=checked.VERSION,
            engine=digest(Path(checked.__file__)),
            parent=digest(field.CARD),
            thresholds=thresholds,
            calibration=digest(OUT / "confirmation-calibration.json"),
        ),
    )
    print(counts, thresholds, flush=True)


def draw():
    for group in GROUPS:
        obs = dict(bench.parallel(observation, bench.jobs([group])))
        for r in obs.values():
            r["confirmed"] = checked.select(r["options"], checked.settings())
        file = WORK / (group + "-observations.json")
        write(file, obs)
        write(
            OUT / (group + "-confirmation.json"),
            dict(roofs=len(obs), predictions=digest(file), model=digest(checked.CARD)),
        )
        print(group, len(obs), flush=True)


def grade():
    rows = []
    previous = set()
    for group in bench.FRESH + ("calibrate", "fit", "rankfit"):
        previous.update(r["id"] for _, r in bench.jobs([group]))
    for tile in read(OUT / "training-sources.json"):
        previous.update(r["id"] for r in read(WORK / (tile + ".json")))
    for group in GROUPS:
        data = WORK / (group + "-observations.json")
        seal = read(OUT / (group + "-confirmation.json"))
        assert digest(data) == seal["predictions"] and digest(checked.CARD) == seal["model"]
        obs = read(data)
        assert not previous.intersection(obs)
        previous.update(obs)
        truth = read(aerial.WORK / group / "answers.json")
        before_seal = read(OUT / (group + "-before.json"))
        for _, r in bench.jobs([group]):
            uid, g = r["id"], r["g"]
            rec = obs[uid]
            f = WORK / "before" / group / (uid + ".json")
            assert digest(f) == before_seal[uid]
            prior = read(f)
            assert rec["eave"] == prior["eave"] and rec["photo"] == prior["photo"] == r["photo"]
            ref = bench.truth(r, truth[uid])
            base = prior["lines"]
            row = dict(
                id=uid,
                group=group,
                shape=truth[uid]["group"],
                dark=rec["dark"],
                paired=rec["paired"],
            )
            for k, v in [
                ("before", []),
                ("withReview", prior["review"]),
                ("wide", rec["options"]),
                ("confirmed", rec["confirmed"]),
            ]:
                row[k] = bench.scored(ref, base + v, g)
            rows.append(row)

    def summary(items):
        return {
            stage: {k: bench.accumulated(r[stage][k] for r in items) for k in field.KINDS}
            for stage in ("before", "withReview", "wide", "confirmed")
        }

    dark = [r for r in rows if r["dark"] >= 0.14]
    write(
        OUT / "confirmation-results.json",
        dict(
            roofs=len(rows),
            locations=dict(Counter(r["group"] for r in rows)),
            paired=sum(r["paired"] for r in rows),
            total=summary(rows),
            dark=dict(roofs=len(dark), scores=summary(dark)),
            byShape={
                s: summary([r for r in rows if r["shape"] == s])
                for s in ("valley", "step", "control")
            },
        ),
    )
    write(WORK / "confirmation-cases.json", rows)
    print("Confirmed", len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("calibrate", "draw", "grade"))
    {"calibrate": calibrate, "draw": draw, "grade": grade}[cli.parse_args().action]()
    if sys.platform == "darwin":
        os._exit(0)

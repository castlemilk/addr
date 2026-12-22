"""Freeze a second pass for gable steps. Preserve the first-pass evaluation."""

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import roof_gable_returns as trial
from . import evaluate_joint_pitches as study
from .evaluate_joint_pitches import (
    FIRST,
    OUT,
    PROTECT,
    SECOND,
    WORK,
    aggregate,
    image,
    initialise_runtime,
    judge,
)
from .validate_valley_geographies import compact, digest, read, write

ROOT = WORK / "steps"
VIEW = OUT / "review-data"


def version():
    return dict(
        original=study.fingerprint(),
        policy=digest(trial.POLICY),
        returnCode=digest(Path(trial.__file__)),
        comparison=digest(Path(__file__)),
        minimum=trial.threshold(),
    )


def predict(job):
    part, row = job
    uid = row["id"]
    name = uid + ".json"
    p = read(study.FROZEN / name)
    if p["info"]["joint"]:
        return uid, None
    photo = image(row)
    b, shape, g = study.original(part, row, photo)
    if compact(b) != p["after"]:
        raise ValueError("Changed first pass")
    h = trial.revise(b, photo, shape, g)
    if h is b:
        return uid, None
    if uid in PROTECT or b.get("eaveKeypoints") != h.get("eaveKeypoints"):
        raise ValueError("Protected geometry changed")
    dest = ROOT / name
    write(dest, h)
    return uid, digest(dest)


def seal(extended):
    return ROOT / ("extra.json" if extended else "first.json")


def freeze(extended):
    ROOT.mkdir(parents=True, exist_ok=True)
    sig = version()
    if extended and sig != read(seal(False))["code"]:
        raise ValueError("The second pass must be fixed before additional testing")
    if not study.seal_path(extended).exists():
        study.freeze(extended)
    inputs = read(study.seal_path(extended))
    if inputs["code"] != sig["original"] or inputs["baseline"] != study.verify_source(extended):
        raise ValueError("Changed input")
    job = [(k, r) for k, rows in study.groups(extended).items() for r in rows]
    if any(
        digest(study.FROZEN / (uid + ".json")) != sha for uid, sha in inputs["drawings"].items()
    ):
        raise ValueError("Changed parent drawing")
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        decisions = dict(pool.map(predict, job, chunksize=5))
    if sig != version() or set(decisions) != set(inputs["drawings"]):
        raise ValueError("Changed collection")
    write(
        seal(extended), dict(code=sig, first=digest(study.seal_path(extended)), results=decisions)
    )
    print(
        "Locked",
        len(decisions),
        "drawings",
        sum(bool(x) for x in decisions.values()),
        "step fits",
        flush=True,
    )


def bundle(extended):
    locked = read(seal(extended))
    if locked["code"] != version() or locked["first"] != digest(study.seal_path(extended)):
        raise ValueError("Changed trial")
    rows = study.bundle(extended)
    signed = judge.local_answers()
    for c in rows:
        uid = c["id"]
        c["initial"] = c["after"]["score"]
        c["sarnen"] = uid in (FIRST, SECOND) or (
            c["region"] == "Sarnen" and c["fresh"] and c["initial"]["misses"] > 0
        )
        if locked["results"][uid] is None:
            continue
        file = ROOT / (uid + ".json")
        if digest(file) != locked["results"][uid]:
            raise ValueError("Changed output")
        graph = read(file)
        pred = read(study.FROZEN / (uid + ".json"))
        study.historical(c, {**pred, "after": compact(graph)}, signed)
        c["info"].update(
            joint=graph["jointPitches"],
            returns=graph["pitchReturns"],
            drawn={v["id"]: v["score"] for v in graph["lines"] if v["kind"] == "valley"},
        )
        c["changes"] = [
            dict(
                id=v["id"],
                points=v["points"],
                kind="photographed valley" if v["kind"] == "valley" else "fitted ridge",
            )
            for v in graph["lines"]
        ]
        a, b = [set(c[k]["score"]["matchIndices"]) for k in ("before", "after")]
        c.update(
            recovered=sorted(b - a),
            lost=sorted(a - b),
            withNomination=dict(score=c["after"]["score"]),
        )
    return rows


def report(extended):
    rows = bundle(False)
    if extended:
        rows.extend(bundle(True))
    summaries = defaultdict(list)
    photos = {}
    for c in rows:
        uid = c["id"]
        if c["fresh"] or c["extension"] or c["balanced"]:
            label = "extension" if c["extension"] else "fresh" if c["fresh"] else "balanced"
            summaries[label].append(c)
            summaries[label + "-" + c["sourceTown"]].append(c)
            summaries[label + "-" + (c["before"].get("family") or "other")].append(c)
            photos[uid] = dict(region=c["sourceTown"], extra=c["extension"], sha=c["sha"])
        if c["group"].startswith("signed"):
            summaries[c["group"]].append(c)
            if c["group"] == "signed-fold-test":
                summaries["registered"].append({**c, **c.get("aligned", {})})
        if uid in (*PROTECT, FIRST, SECOND) or c["changes"]:
            summaries[uid].append(c)
        if c["changes"]:
            print(
                c["name"],
                c["info"]["joint"]["method"],
                c["before"]["score"],
                c["after"]["score"],
                flush=True,
            )
    groups = {
        k: dict(
            **aggregate(batch),
            recovered=sum(len(c["recovered"]) for c in batch),
            lost=sum(len(c["lost"]) for c in batch),
        )
        for k, batch in summaries.items()
    }
    for label in ("fresh", "balanced", "extension", "registered"):
        if label in groups:
            print(label, groups[label], flush=True)
    VIEW.mkdir(exist_ok=True)
    write(VIEW / "fresh-index.json", photos)
    cases = VIEW / "cases.jsonl.gz"
    cases.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in rows
            ).encode(),
            mtime=0,
        )
    )
    write(
        OUT / "checked.json",
        dict(
            version=version(),
            casesSha256=digest(cases),
            groups=groups,
            first=digest(seal(False)),
            extra=digest(seal(True)) if extended else None,
        ),
    )
    judge.write_register(rows, destination=VIEW, mode="jointpitches")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extension", action="store_true")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        freeze(args.extension)
    report(args.extension)

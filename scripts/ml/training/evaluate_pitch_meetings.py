"""Compare the earlier release with the frozen pitch model on the same photos."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon

from .. import roof_pitch_meetings as model
from . import evaluate_valley_release as old
from . import score_wider_valleys as judge
from .pitch_meeting_sources import FRESH, OUT, REMAINING, WORK
from .train_pitch_meetings import image, initialise_runtime, reference_pairs, src
from .validate_valley_geographies import compact, digest, read, write

FROZEN = WORK / "drawings"
GREEN = old.common.GREEN


def fingerprint(screen=False):
    return {
        **old.fingerprint(),
        **{
            p.name: digest(p)
            for p in [
                model.MODEL.with_suffix(".json"),
                model.MODEL.with_suffix(".npz"),
                Path(model.__file__),
            ]
        },
        "new-survey": digest(OUT / "sample.json"),
        "parent-graphs": digest(FRESH / "graphs/seal.json"),
        "remaining-roster": digest(OUT / "remaining.json"),
        "remaining-graphs": None if screen else digest(REMAINING / "graphs/seal.json"),
        "release": digest(old.FROZEN / "seal.json"),
        "release-new": digest(old.NOVEL / "seal.json"),
    }


def splits():
    s = old.splits()
    fresh = read(FRESH / "roster.json")
    if len(fresh) != 400 or digest(FRESH / "roster.json") != read(OUT / "sample.json")["roster"]:
        raise ValueError("Changed fresh roster")
    confirm = read(REMAINING / "roster.json")
    if digest(REMAINING / "roster.json") != read(OUT / "remaining.json")["roster"]:
        raise ValueError("Changed reserve")
    for key in (lambda q: q["id"], lambda q: q["image"]["sha256"]):
        ids = set(map(key, fresh + confirm))
        if len(ids) != 400 + len(confirm) or any(
            ids.intersection(map(key, rows)) for rows in s.values()
        ):
            raise ValueError("Roof reused")
    groups = dict(
        test=[
            r
            for r in s["test"]
            if not r["id"].startswith("ID_") and r["group"].startswith("signed")
        ],
        previous=s["previous"],
        fresh=s["fresh"],
        novel=fresh,
        confirm=confirm,
    )
    if len(groups["test"]) != 12:
        raise ValueError("Local group")
    ids = {q["id"] for rows in groups.values() for q in rows}
    hashes = {q["image"]["sha256"] for rows in groups.values() for q in rows}
    for key in ("train", "calibration"):
        path = src.OUT / (key + "-annotations.jsonl.gz")
        if digest(path) != model.weights()[0][key]["source"]:
            raise ValueError("Changed development data")
        with gzip.open(path) as f:
            if any(q["id"] in ids or q["sha"] in hashes for q in map(json.loads, f)):
                raise ValueError("Training overlap")
    return groups


def draw(job):
    part, row = job
    uid = row["id"]
    photo = image(row)
    if part in ("novel", "confirm"):
        saved = read((FRESH if part == "novel" else REMAINING) / "graphs" / (uid + ".json"))
        if saved["sha"] != row["image"]["sha256"]:
            raise ValueError("Image mismatch")
        graph = saved["graph"]
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        shape = model.base.first.active(roof, graph)
        g = row["metresPerPixel"]
    else:
        graph, shape, g = old.source(part, row, photo)
    b = old.model.revise(graph, photo, shape, g)
    if part not in ("novel", "confirm"):
        prior = read((old.NOVEL if part == "fresh" else old.FROZEN) / (uid + ".json"))
        if prior["after"] != compact(b) or prior["sha"] != row["image"]["sha256"]:
            raise ValueError("Drift " + uid)
    inspect = {}
    trial = model.revise(b, photo, shape, g, inspect=inspect)
    if uid in (GREEN, "edit-" + GREEN) and b != trial:
        raise ValueError("Changed Greenville")
    # Audit proposal availability separately from eligibility for automatic use.
    if part == "fresh" and not inspect:
        paths = model.generate(model.geometry(photo, shape, g))
        inspect = dict(paths=paths.tolist(), options=[], protected=True)
    if part != "fresh":
        inspect = {}
    info = trial.get("pitchMeetings", {})
    actions = [
        dict(kind="role to review", id=q["id"], points=q["points"])
        for q in b["lines"]
        if q["id"] in info.get("review", {})
    ]
    actions.extend(
        dict(
            kind="photographed valley" if q["kind"] == "valley" else "fitted " + q["kind"],
            id=q["id"],
            points=q["points"],
        )
        for q in trial["lines"]
        if q["id"] in info.get("drawn", {}) or q["id"] in info.get("fitted", [])
    )
    ring = trial.get("eaveKeypoints", {})
    file = FROZEN / (uid + ".json")
    write(
        file,
        dict(
            id=uid,
            part=part,
            sha=row["image"]["sha256"],
            g=g,
            before=compact(b),
            after=compact(trial),
            info=info,
            audit=inspect,
            changes=actions,
            boundary=b.get("canopyEave"),
            fittedRing=ring.get("ring") if ring.get("source") == model.VERSION else None,
        ),
    )
    return uid, digest(file)


def freeze(screen=False):
    code = fingerprint(screen)
    report = read(old.OUT / "comparison.json")
    if code["release"] != report["seal"] or code["release-new"] != report["freshSeal"]:
        raise ValueError("Parent drift")
    sources = [old.FROZEN, old.NOVEL, FRESH / "graphs"]
    if not screen:
        sources.append(REMAINING / "graphs")
    for root in sources:
        seal = read(root / "seal.json")
        if seal["code"] != old.fingerprint() or any(
            digest(root / (uid + ".json")) != sha for uid, sha in seal["drawings"].items()
        ):
            raise ValueError("Stale source " + str(root))
    jobs = [(k, r) for k, rows in splits().items() if not screen or k != "confirm" for r in rows]
    FROZEN.mkdir(parents=True, exist_ok=True)
    hashes = {}
    partial = FROZEN / "screen.json"
    if not screen and partial.exists():
        saved = read(partial)
        if saved["code"] == fingerprint(True):
            hashes = {
                k: v for k, v in saved["drawings"].items() if digest(FROZEN / (k + ".json")) == v
            }
    pending = [(k, r) for k, r in jobs if r["id"] not in hashes]
    with ProcessPoolExecutor(5, initializer=initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(draw, pending, chunksize=5), 1):
            hashes[uid] = sha
            if i % 100 == 0:
                print(i, "frozen", flush=True)
    if code != fingerprint(screen) or len(hashes) != len(jobs):
        raise ValueError("Recheck inputs")
    write(partial if screen else FROZEN / "seal.json", dict(code=code, drawings=hashes))
    print(len(hashes), "sealed", flush=True)


def check_targets(case, pred, goals, rows):
    g = case["g"]
    audit = pred["audit"]
    marks = np.asarray(case["reference"]) * g
    options = {}
    for k in ("paths", "options"):
        match = reference_pairs(audit[k], marks)
        options[k] = match.sum(0).tolist()
    after = set(case["after"]["score"]["matchIndices"])
    for q in goals:
        i = int(q["reference"]) - 1
        if i in case["before"]["score"]["matchIndices"]:
            raise ValueError("Previously matched target")
        found = options["paths"][i]
        fits = options["options"][i]
        state = (
            "drawn"
            if i in after
            else "no candidate"
            if not found
            else "protected"
            if audit.get("protected")
            else "not selected"
            if fits
            else "score or geometry"
        )
        rows.append(
            dict(
                id=case["id"],
                reference=i + 1,
                metres=q["metres"],
                proposals=found,
                legal=fits,
                result=state,
                review=q["review"].replace("valleyrelease", "pitchmeetings"),
            )
        )
        case["noPair"].append(i)
        if found:
            case["newCandidates"].append(i)


def score():
    from collections import Counter

    sig = read(FROZEN / "seal.json")
    if sig["code"] != fingerprint():
        raise ValueError("Predictions are stale")
    study = read(OUT / "sample.json")
    if any(digest(FRESH / key / "answers.json") != sha for key, sha in study["answers"].items()):
        raise ValueError("Fresh reference changed")
    reserve = read(OUT / "remaining.json")
    if any(
        digest(REMAINING / key / "answers.json") != sha for key, sha in reserve["answers"].items()
    ):
        raise ValueError("Changed reserve answers")
    prior = old.OUT / "cases.jsonl.gz"
    if digest(prior) != read(old.OUT / "comparison.json")["casesSha256"]:
        raise ValueError("Old reference changed")
    with gzip.open(prior) as f:
        base = {c["id"]: c for c in map(json.loads, f)}
    goals = defaultdict(list)
    with (old.OUT / "fresh-misses.csv").open() as f:
        for q in csv.DictReader(f):
            if q["result"] == "no candidate":
                goals[q["id"]].append(q)
    photos = {}
    signed = judge.local_answers()
    groups = defaultdict(list)
    audit = []
    rows = []
    for part, roster in splits().items():
        for row in roster:
            uid = row["id"]
            file = FROZEN / (uid + ".json")
            if digest(file) != sig["drawings"][uid]:
                raise ValueError("Changed inference")
            pred = read(file)
            if pred["sha"] != row["image"]["sha256"] or part != pred["part"]:
                raise ValueError("Wrong input")
            if part in ("novel", "confirm"):
                with patch.object(judge, "WORK", FRESH if part == "novel" else REMAINING):
                    c = judge.format_case(row, pred, {}, {})
                photos[uid] = dict(region=row["region"], sha=pred["sha"], extra=part == "confirm")
            else:
                c = base[uid]
                if c["after"]["lines"] != pred["before"]["lines"]:
                    raise ValueError("Baseline changed")
                c["before"] = c["after"]
                c["after"] = {k: v for k, v in pred["after"].items() if k != "eave"}
                lines = judge.metric_lines(
                    [v for v in c["after"]["lines"] if v["kind"] == "valley"], pred["g"]
                )
                if part == "test":
                    answers, complete = signed[uid]
                else:
                    answers = dict(
                        valley=(np.asarray(c["reference"]) * pred["g"]).tolist(), ridge=[], hip=[]
                    )
                    complete = True
                c["after"]["score"] = judge.score(answers, lines, complete)
                if c.get("aligned"):
                    aligned = c["aligned"]
                    translated = {
                        k: (np.asarray(v).reshape(-1, 2, 2) + aligned["offset"]).tolist()
                        for k, v in answers.items()
                    }
                    aligned["before"] = aligned["after"]
                    aligned["after"] = dict(score=judge.score(translated, lines, complete))
            b, t = [set(c[arm]["score"]["matchIndices"]) for arm in ("before", "after")]
            info = pred["info"]
            for q in pred["changes"]:
                if q["id"] in info.get("fitted", []):
                    q["replaces"] = q["id"]
            c.update(
                fresh=part == "confirm",
                screen=part == "novel",
                prior400=part == "fresh",
                previous=part == "previous",
                examples=uid.startswith(("ID_A0500617-", "ID_E2074593-")),
                changes=pred["changes"],
                info=info,
                fittedRing=pred["fittedRing"],
                roleReviews=info.get("review", {}),
                newCandidates=[],
                noPair=[],
                recovered=sorted(t - b),
                lost=sorted(b - t),
                suggestions=[],
                withNomination=dict(score=c["after"]["score"]),
                nomination=None,
                crestPair=None,
                boundary=c.get("boundary") or pred["boundary"],
                layout={},
            )
            c["oldBoundary"] = c["boundary"]
            if uid in goals:
                check_targets(c, pred, goals[uid], audit)
            label = dict(
                confirm="fresh", novel="screen", fresh="prior400", previous="earlier400"
            ).get(part, c["group"])
            groups[label].append(c)
            if c["group"] == "signed-fold-test":
                aligned = {**c, **c.get("aligned", {})}
                groups["local-registration-check"].append(aligned)
                if uid == GREEN:
                    groups["Greenville-registered"].append(aligned)
            if uid in (GREEN, "edit-" + GREEN):
                groups[uid].append(c)
            rows.append(c)
    if len(audit) != 84 or len(rows) != 1212 + len(reserve["inputs"]):
        raise ValueError("Incomplete scoring")
    summary = {}
    for key, rr in groups.items():
        summary[key] = dict(
            **old.old.aggregate(rr),
            recovered=sum(len(c["recovered"]) for c in rr),
            lost=sum(len(c["lost"]) for c in rr),
            fitted=sum(bool(c["info"].get("fitted")) for c in rr),
            moved=sum(len(c["roleReviews"]) for c in rr),
            added=sum(len(c["info"].get("drawn", [])) for c in rr),
        )
        print(key, summary[key], flush=True)
    for k, v in [("prior400", "fresh"), ("earlier400", "previous")]:
        if summary[k]["before"] != read(old.OUT / "comparison.json")["groups"][v]["after"]:
            raise ValueError("Earlier totals changed")
    with (OUT / "missing-84.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)
    cases = OUT / "cases.jsonl.gz"
    cases.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(q, allow_nan=False, separators=(",", ":")) + "\n" for q in rows
            ).encode(),
            mtime=0,
        )
    )
    judge.write_register(rows, destination=OUT, mode="pitchmeetings")
    write(OUT / "fresh-index.json", photos)
    tally = Counter(q["result"] for q in audit)
    write(
        OUT / "comparison.json",
        dict(
            groups=summary,
            casesSha256=digest(cases),
            audit=tally,
            seal=digest(FROZEN / "seal.json"),
            model=fingerprint(),
        ),
    )
    print(tally)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(screen=lambda: freeze(True), draw=freeze, score=score)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()

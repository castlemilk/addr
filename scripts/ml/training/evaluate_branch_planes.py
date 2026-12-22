"""Seal before/after drawing pairs before scoring the independent 400."""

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

from .. import roof_branch_planes as model
from . import evaluate_shadow_planes as old
from . import score_wider_valleys as judge
from .branch_plane_sources import FRESH, OUT, WORK, separate
from .train_pitch_meetings import image, initialise_runtime, src
from .validate_valley_geographies import compact, digest, read, write

FROZEN = WORK / "checked"
GREEN = old.GREEN
LUGANO = "ID_ADB2ACE6-87A6-4153-BDDB-96CE39963E23"


def fingerprint():
    return {
        **old.fingerprint(),
        "parent-seal": digest(old.FROZEN / "seal.json"),
        "sample-G": digest(OUT / "sample.json"),
        "graphs-G": digest(FRESH / "graphs/seal.json"),
        **{
            p.name: digest(p)
            for p in [
                model.MODEL.with_suffix(".npz"),
                model.MODEL.with_suffix(".json"),
                Path(model.__file__),
                Path(model.core.__file__),
                model.DECISIONS,
            ]
        },
    }


def splits():
    s = old.splits()
    rows = read(FRESH / "roster.json")
    if len(rows) != 400 or digest(FRESH / "roster.json") != read(OUT / "sample.json")["roster"]:
        raise ValueError("Changed evaluation set")
    separate(rows)
    study = rows
    ids = {r["id"] for r in study}
    hashes = {r["image"]["sha256"] for r in study}
    card = model.weights()[0]
    tiles = {r["tile"] for r in study}
    for role in ["train", "calibration"]:
        if set(card[role]["tiles"]) & tiles:
            raise ValueError("Tile overlap")
        path = src.OUT / (role + "-annotations.jsonl.gz")
        if digest(path) != card[role]["source"]:
            raise ValueError("Changed source")
        with gzip.open(path) as f:
            if any(r["id"] in ids or r["sha"] in hashes for r in map(json.loads, f)):
                raise ValueError("Training or validation leak")
    return dict(
        test=s["test"],
        prior400=s["prior400"],
        screen=s["confirmation"],
        fresh=rows,
    )


def draw(job):
    part, row = job
    uid = row["id"]
    sha = row["image"]["sha256"]
    photo = image(row)
    if part in ("fresh", "screen"):
        source = FRESH if part == "fresh" else old.final.FRESH
        saved = read(source / "graphs" / (uid + ".json"))
        if saved["sha"] != sha:
            raise ValueError(uid)
        graph = saved["graph"]
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        shape = model.planes.base.first.active(roof, graph)
        g = row["metresPerPixel"]
    else:
        graph, shape, g = old.old.old.old.old.source(
            "test" if part == "test" else "fresh", row, photo
        )
    b = graph
    for rev in (
        old.old.old.old.old.model,
        old.old.old.old.model,
        old.old.old.model,
        old.old.model,
        old.old.roles,
        old.model,
    ):
        b = rev.revise(b, photo, shape, g)
    if part != "fresh":
        baseline = read(old.FROZEN / (uid + ".json"))
        if compact(b) != baseline["after"] or baseline["sha"] != sha:
            raise ValueError("Earlier drawing drift " + uid)
    trial = model.revise(b, photo, shape, g)
    if uid in (GREEN, "edit-" + GREEN, LUGANO) and b != trial:
        raise ValueError("Protected roof changed " + uid)
    info = dict(
        alignment=b.get("planeIntersections", {}).get("alignment"),
        shadow=b.get("shadowPlanes"),
        branch=trial.get("branchPlanes"),
    )
    info["drawn"] = {
        v["id"]: v.get("score")
        for v in model.planes.base.previous(trial)
        if all(h["id"] != v["id"] for h in b["lines"])
    }
    info["review"] = {
        v["id"]: "Weak valley evidence"
        for v in model.planes.base.previous(b)
        if all(h["id"] != v["id"] for h in trial["lines"])
    }
    info["fitted"] = [
        v["id"]
        for v in trial["lines"]
        if v not in b["lines"] and any(h["id"] == v["id"] for h in b["lines"])
    ]
    actions = [
        dict(kind="role to review", id=v["id"], points=v["points"])
        for v in b["lines"]
        if v["id"] in info["review"]
    ]
    actions.extend(
        dict(
            kind="photographed valley" if v["kind"] == "valley" else "fitted " + v["kind"],
            id=v["id"],
            points=v["points"],
        )
        for v in trial["lines"]
        if v not in b["lines"]
    )
    file = FROZEN / (uid + ".json")
    write(
        file,
        dict(
            id=uid,
            part=part,
            sha=sha,
            g=g,
            before=compact(b),
            after=compact(trial),
            info=info,
            changes=actions,
            boundary=b.get("canopyEave"),
            fittedRing=trial["eaveKeypoints"]["ring"]
            if trial.get("shadowPlanes", {}).get("correction")
            else b.get("eaveKeypoints", {}).get("ring")
            if b.get("eaveKeypoints", {}).get("applied")
            else None,
            beforeRing=b.get("eaveKeypoints", {}).get("ring")
            if b.get("eaveKeypoints", {}).get("applied")
            else None,
        ),
    )
    return uid, digest(file)


def freeze():
    code = fingerprint()
    if code["parent-seal"] != read(old.OUT / "comparison.json")["seal"]:
        raise ValueError("Changed baseline")
    for folder in [FRESH / "graphs", old.FROZEN]:
        seal = read(folder / "seal.json")
        if seal["code"] != old.fingerprint() or any(
            digest(folder / (uid + ".json")) != sha for uid, sha in seal["drawings"].items()
        ):
            raise ValueError("Changed graph " + str(folder))
    jobs = [(part, row) for part, rs in splits().items() for row in rs]
    FROZEN.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        for j, (uid, sha) in enumerate(pool.map(draw, jobs, chunksize=6), 1):
            hashes[uid] = sha
            if j % 50 == 0:
                print(j, "frozen", flush=True)
    if code != fingerprint() or len(hashes) != len(jobs):
        raise ValueError("Review inputs")
    write(FROZEN / "seal.json", dict(code=code, drawings=hashes))
    print(len(hashes), "sealed", flush=True)


def check_targets(c, goals, audit):
    b, t = [set(c[k]["score"]["matchIndices"]) for k in ["before", "after"]]
    for q in goals:
        idx = int(q["reference"]) - 1
        if idx in b:
            raise ValueError("Earlier miss changed")
        if q["result"].startswith("no"):
            c["noPair"].append(idx)
        audit.append(
            {
                **q,
                "baseline": q["result"],
                "result": "recovered" if idx in t else "still missing",
                "review": "http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation?model=branchplanes#"
                + c["id"],
            }
        )


def score():
    from collections import Counter

    sig = read(FROZEN / "seal.json")
    if sig["code"] != fingerprint():
        raise ValueError("Predictions are stale")
    study = read(OUT / "sample.json")
    if any(
        digest(FRESH / key / "answers.json") != sample["answers"]
        for key, sample in study["cities"].items()
    ):
        raise ValueError("Fresh reference changed")
    prior = old.OUT / "cases.jsonl.gz"
    if digest(prior) != read(old.OUT / "comparison.json")["casesSha256"]:
        raise ValueError("Old reference changed")
    with gzip.open(prior) as f:
        base = {c["id"]: c for c in map(json.loads, f)}
    goals = defaultdict(list)
    with (old.OUT / "candidate-audit.csv").open() as f:
        for q in csv.DictReader(f):
            if q["group"] == "confirmation":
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
            if part == "fresh":
                with patch.object(judge, "WORK", FRESH):
                    c = judge.format_case(row, pred, {}, {})
                photos[uid] = dict(region=row["region"], sha=pred["sha"], extra=False)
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
                fresh=part == "fresh",
                confirmation=False,
                screen=part == "screen",
                prior400=part == "prior400",
                previous=part == "previous",
                examples=uid.startswith(
                    ("ID_ADB2ACE6-", "ID_28895B85-", "ID_A04126C4-", "ID_B2DEE8A1-")
                ),
                changes=pred["changes"],
                info=info,
                fittedRing=pred["fittedRing"],
                beforeRing=pred["beforeRing"],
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
                check_targets(c, goals[uid], audit)
            label = c["group"] if part == "test" else part
            groups[label].append(c)
            if c["group"] == "signed-fold-test":
                aligned = {**c, **c.get("aligned", {})}
                groups["local-registration-check"].append(aligned)
                if uid == GREEN:
                    groups["Greenville-registered"].append(aligned)
            if uid in (GREEN, "edit-" + GREEN):
                groups[uid].append(c)
            rows.append(c)
    if (
        len(audit) != 69
        or sum(r["baseline"].startswith("no") for r in audit) != 56
        or len(rows) != 1212
    ):
        raise ValueError("Incomplete scoring")
    summary = {}
    for key, rr in groups.items():
        summary[key] = dict(
            **old.old.old.old.old.old.aggregate(rr),
            recovered=sum(len(c["recovered"]) for c in rr),
            lost=sum(len(c["lost"]) for c in rr),
            fitted=sum(bool(c["info"].get("branch")) for c in rr),
            corrected=sum(bool((c["info"].get("shadow") or {}).get("correction")) for c in rr),
            moved=sum(len(c["roleReviews"]) for c in rr),
            registrations=sum(bool(c["info"].get("alignment")) for c in rr),
            added=sum(len(c["info"].get("drawn", [])) for c in rr),
        )
        print(key, summary[key], flush=True)
    for k, v in [
        ("prior400", "prior400"),
        ("screen", "confirmation"),
        ("signed-fold-test", "signed-fold-test"),
        ("signed-original", "signed-original"),
    ]:
        if summary[k]["before"] != read(old.OUT / "comparison.json")["groups"][v]["after"]:
            raise ValueError("Earlier totals changed")
    with (OUT / "missed-69.csv").open("w", newline="") as f:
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
    judge.write_register(rows, destination=OUT, mode="branchplanes")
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
    stages = dict(draw=freeze, score=score)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()

"""Reproduce each earlier drawing and freeze the new release before judging."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_valley_release as model
from . import evaluate_valley_layouts as old
from . import evaluate_valley_selection as common
from . import score_wider_valleys as judge
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import compact, digest, read, write
from .valley_release_sources import CONFIRM, FRESH, OUT, SCREEN, WORK

FROZEN = WORK / "drawings"
NOVEL = WORK / "new"


def fingerprint():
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
        "release-sample": digest(OUT / "sample.json"),
        "confirmation-sample": digest(OUT / "confirmation-sample.json"),
        "confirmation-parent": digest(CONFIRM / "graphs/seal.json"),
        "screen-parent": digest(SCREEN / "graphs/seal.json"),
        "release-sample-check": digest(OUT / "check-sample.json"),
        "release-parent": digest(FRESH / "graphs/seal.json"),
        "layouts": digest(old.FROZEN / "seal.json"),
        "layouts-new": digest(old.NOVEL / "seal.json"),
    }


def source(part, row, image):
    uid = row["id"]
    if part in ("fresh", "screen", "extra", "previous"):
        g = row["metresPerPixel"]
        roof = Polygon(row["eave"]["ring"], row["eave"].get("holes", []))
        raw = read(
            dict(fresh=FRESH, screen=SCREEN, extra=CONFIRM, previous=old.FRESH)[part]
            / "graphs"
            / (uid + ".json")
        )
        if raw["sha"] != row["image"]["sha256"]:
            raise ValueError("Image mismatch")
        graph = raw["graph"]
        if part == "previous":
            graph = model.parent.revise(graph, image, model.base.first.active(roof, graph), g)
    else:
        raw, roof, _ = old.old.load(old.old.prior.BANK / part / uid)
        g = raw["g"]
        graph = model.parent.drawing(raw["graph"], image, roof, g)
    return graph, model.base.first.active(roof, graph), g


def draw_one(job):
    part, row = job
    uid = row["id"]
    photo = Path(row["image"]["path"])
    if digest(photo) != row["image"]["sha256"]:
        raise ValueError("Changed photo")
    with Image.open(photo) as im:
        view = im.convert("RGB")
        graph, shape, g = source(part, row, view)
        prev = {}
        if part not in ("screen", "fresh", "extra"):
            prev = read((old.NOVEL if part == "previous" else old.FROZEN) / (uid + ".json"))
            if compact(graph) != prev["after"] or prev["sha"] != row["image"]["sha256"]:
                raise ValueError("Baseline drift " + uid)
        trial = model.revise(graph, view, shape, g)
    if uid in (common.GREEN, "edit-" + common.GREEN) and graph != trial:
        raise ValueError("Changed Greenville")
    info = trial.get("valleyRelease", {})
    review = info.get("review", {})
    changes = [
        dict(kind="role to review", id=q["id"], points=q["points"])
        for q in graph["lines"]
        if q["id"] in review
    ]
    changes.extend(
        dict(kind="photographed valley", id=q["id"], points=q["points"])
        for q in trial["lines"]
        if q["id"] in info.get("drawn", {})
    )
    boundary = prev.get("boundary", graph.get("canopyEave"))
    dest = (NOVEL if part in ("screen", "fresh", "extra") else FROZEN) / (uid + ".json")
    write(
        dest,
        dict(
            id=uid,
            g=g,
            sha=row["image"]["sha256"],
            region=row["region"],
            before=compact(graph),
            after=compact(trial),
            oldBoundary=boundary,
            boundary=boundary,
            changes=changes,
            release=info,
            review=review,
            decision={} if changes else prev.get("decision", {}),
            error=graph.get("error"),
        ),
    )
    return part in ("screen", "fresh", "extra"), uid, digest(dest)


def splits():
    historic, confirm, earlier = old.splits()
    sample = read(OUT / "check-sample.json")
    if read(OUT / "sample.json")["rosterSha"] != digest(SCREEN / "roster.json"):
        raise ValueError("Screen roster changed")
    screen = read(SCREEN / "roster.json")
    if sample["rosterSha"] != digest(FRESH / "roster.json"):
        raise ValueError("Changed roster")
    fresh = read(FRESH / "roster.json")
    extra = read(CONFIRM / "roster.json")
    if len(extra) != 160 or read(OUT / "confirmation-sample.json")["rosterSha"] != digest(
        CONFIRM / "roster.json"
    ):
        raise ValueError("Additional roster changed")
    combined = screen + fresh + extra
    previous = historic + confirm + earlier
    if len(fresh) != 400 or {q["tile"] for q in fresh} != {q["tile"] for q in earlier}:
        raise ValueError("Different survey areas")
    for key in (lambda r: r["id"], lambda r: r["image"]["sha256"]):
        ids = set(map(key, combined))
        if len(ids) != 960 or ids.intersection(map(key, previous)):
            raise ValueError("Repeated roof")
    from .valley_outlet_sources import OUT as ann

    ids = {r["id"] for r in combined}
    hashes = {r["image"]["sha256"] for r in combined}
    for key in ("train", "calibration"):
        with gzip.open(ann / (key + "-annotations.jsonl.gz")) as f:
            if any(q["sha"] in hashes or q["id"] in ids for q in map(json.loads, f)):
                raise ValueError("Development overlap")
    return dict(
        test=historic,
        confirmation=confirm,
        previous=earlier,
        screen=screen,
        fresh=fresh,
        extra=extra,
    )


def freeze():
    for folder in (NOVEL, FROZEN):
        folder.mkdir(exist_ok=True, parents=True)
    report = read(old.OUT / "comparison.json")
    code = fingerprint()
    if code["layouts"] != report["seal"] or code["layouts-new"] != report["freshSeal"]:
        raise ValueError("Baseline changed")
    for folder in (
        old.FROZEN,
        old.NOVEL,
        CONFIRM / "graphs",
        SCREEN / "graphs",
        FRESH / "graphs",
        old.FRESH / "graphs",
    ):
        seal = read(folder / "seal.json")
        expected = old.old.fingerprint() if folder == old.FRESH / "graphs" else old.fingerprint()
        if seal["code"] != expected:
            raise ValueError("Inference changed")
        if any(digest(folder / (uid + ".json")) != sig for uid, sig in seal["drawings"].items()):
            raise ValueError("Invalid frozen graph")
    jobs = [(name, r) for name, rows in splits().items() for r in rows]
    files = {False: {}, True: {}}
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        for i, (fresh, uid, sha) in enumerate(pool.map(draw_one, jobs, chunksize=4), 1):
            files[fresh][uid] = sha
            if i % 100 == 0:
                print(i, "sealed", flush=True)
    if code != fingerprint():
        raise ValueError("Model changed during inference")
    for state, path in ((False, FROZEN), (True, NOVEL)):
        write(path / "seal.json", dict(code=code, drawings=files[state]))
    print(len(jobs), "sealed", flush=True)


def score():
    shifts = read(old.old.prior.parent.ALIGNMENT)["roofs"]
    with (old.OUT / "fresh-misses.csv").open() as f:
        skipped = list(csv.DictReader(f))
    goals = defaultdict(dict)
    for q in skipped:
        goals[q["id"]][int(q["reference"]) - 1] = q

    def diagnostic(case, pred, answers, complete, groups):
        uid = case["id"]
        before, after = [set(case[k]["score"]["matchIndices"]) for k in ("before", "after")]
        case.pop("aligned", None)
        prior = case.get("fresh", False)
        if prior:
            if case["group"] != "survey" or groups["survey"].pop() is not case:
                raise ValueError("Unexpected group")
            groups["previous"].append(case)
        target = []
        for j, q in goals.get(uid, {}).items():
            if not prior or j in before:
                raise ValueError("Target already matched")
            q["after"] = "matched" if j in after else "miss"
            q["review"] = q["review"].replace("model=valleylayouts", "model=valleyrelease")
            if q["result"] == "placement available":
                target.append(j)
        case.update(
            oldBoundary=pred["oldBoundary"],
            screen=False,
            extra=False,
            previous=prior,
            fresh=False,
            conflict=False,
            layout={},
            release=pred["release"],
            roleReviews=pred["review"],
            newCandidates=sorted(target),
            noPair=[],
            recovered=sorted(after - before),
            lost=sorted(before - after),
        )
        if target:
            groups["placeable"].append(case)
        if case["group"] != "signed-fold-test":
            return
        record = shifts.get(uid, {})
        t = dict(case)
        if record.get("twoChecksAgree"):
            offset = np.asarray(record["featureOffsetMetres"])
            ref = {
                k: (np.asarray(v).reshape(-1, 2, 2) + offset).tolist() for k, v in answers.items()
            }
            aligned = dict(
                reference=(np.asarray(ref["valley"]) / pred["g"]).tolist(),
                offset=offset.tolist(),
                metres=record["offsetM"],
            )
            for arm in ("before", "after"):
                lines = judge.metric_lines(
                    [v for v in pred[arm]["lines"] if v["kind"] == "valley"], pred["g"]
                )
                t[arm] = aligned[arm] = dict(score=judge.score(ref, lines, complete))
            case["aligned"] = aligned
            groups[uid + "-aligned"].append(t)
        groups["local-registration-check"].append(t)

    common.score(
        folder=FROZEN,
        output=OUT,
        baseline=old.OUT,
        mode="valleyrelease",
        verify=fingerprint,
        supplement=diagnostic,
    )
    report = read(OUT / "comparison.json")
    seal = read(NOVEL / "seal.json")
    if seal["code"] != fingerprint():
        raise ValueError("Changed fresh inference")
    photos = {}
    failed = []
    fresh = []
    datasets = splits()
    for label, folder, manifest in (
        ("screen", SCREEN, "sample.json"),
        ("fresh", FRESH, "check-sample.json"),
        ("extra", CONFIRM, "confirmation-sample.json"),
    ):
        if any(
            digest(folder / key / "answers.json") != v["answers"]
            for key, v in read(OUT / manifest)["cities"].items()
        ):
            raise ValueError("Changed survey")
        rr = []
        with patch.object(judge, "WORK", folder):
            for row in datasets[label]:
                uid = row["id"]
                file = NOVEL / (uid + ".json")
                if digest(file) != seal["drawings"][uid]:
                    raise ValueError("Fresh drawing changed")
                pred = read(file)
                if pred["error"]:
                    failed.append(uid)
                photos[uid] = dict(
                    region=row["region"],
                    sha=pred["sha"],
                    screen=label == "screen",
                    extra=label == "extra",
                )
                c = judge.format_case(row, pred, {}, {})
                before, after = [set(c[k]["score"]["matchIndices"]) for k in ("before", "after")]
                c.update(
                    fresh=label == "fresh",
                    extra=label == "extra",
                    screen=label == "screen",
                    boundary=pred["boundary"],
                    oldBoundary=pred["oldBoundary"],
                    changes=pred["changes"],
                    layout={},
                    release=pred["release"],
                    previous=False,
                    conflict=False,
                    roleReviews=pred["review"],
                    noPair=[],
                    newCandidates=[],
                    lost=sorted(before - after),
                    recovered=sorted(after - before),
                    withNomination=dict(score=c["after"]["score"]),
                )
                rr.append(c)
        report["groups"][label] = old.aggregate(rr)
        fresh.extend(rr)
    report.update(
        freshSeal=digest(NOVEL / "seal.json"),
        abstentions=failed,
        registrationSha256=digest(old.old.prior.parent.ALIGNMENT),
    )

    if len(skipped) != 113 or not all("after" in q for q in skipped):
        raise ValueError("Incomplete audit")
    with (OUT / "candidates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(skipped[0]))
        w.writeheader()
        w.writerows(sorted(skipped, key=lambda q: q["result"] != "placement available"))
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        rows = list(map(json.loads, f)) + fresh
    report["recoveries"] = {
        tag: dict(
            total=sum(q["result"] == tag for q in skipped),
            matched=sum(q["result"] == tag and q["after"] == "matched" for q in skipped),
        )
        for tag in sorted({q["result"] for q in skipped})
    }
    for key in ("previous", "fresh", "screen", "extra"):
        rr = [c for c in rows if c[key]]
        if len(rr) != (160 if key == "extra" else 400):
            raise ValueError("Incomplete group")
        report["groups"][key].update(
            recovered=sum(len(c["recovered"]) for c in rr),
            lost=sum(len(c["lost"]) for c in rr),
            drawn=sum(len(c["release"].get("drawn", {})) for c in rr),
            moved=sum(len(c["roleReviews"]) for c in rr),
        )
    for c in rows:
        for kind in ("hip", "ridge"):
            if [q for q in c["before"]["lines"] if q["kind"] == kind] != [
                q for q in c["after"]["lines"] if q["kind"] == kind
            ]:
                raise ValueError("Unexpected change to " + kind)
    data = "".join(json.dumps(c, allow_nan=False, separators=(",", ":")) + "\n" for c in rows)
    (OUT / "cases.jsonl.gz").write_bytes(gzip.compress(data.encode(), mtime=0))
    report["casesSha256"] = digest(OUT / "cases.jsonl.gz")
    judge.write_register(rows, destination=OUT, mode="valleyrelease")
    write(OUT / "fresh-index.json", photos)
    write(OUT / "comparison.json", report)

    print("fresh", report["groups"]["fresh"], report["recoveries"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(draw=freeze, score=score)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()

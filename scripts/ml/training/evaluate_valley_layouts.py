"""Replay the parent, freeze all proposed geometry and only then open survey folds."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_valley_layouts as model
from . import evaluate_valley_choices as old
from . import evaluate_valley_selection as common
from . import score_wider_valleys as judge
from .flat_square_layouts import surveyed
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import compact, digest, read, write
from .valley_layout_sources import FRESH, OUT, WORK

FROZEN = WORK / "drawings"
NOVEL = WORK / "new"
CAL = WORK / "development"


def calibrate_one(args):
    uid, old_sig, source_sig = args
    name = old.prior.BANK / "calibration" / uid
    path = old.RECORDS / "calibration" / uid
    if [digest(path.with_suffix(ext)) for ext in (".json", ".npy")] != old_sig or [
        digest(name.with_suffix(ext)) for ext in (".json", ".npz")
    ] != source_sig:
        raise ValueError("Calibration input changed")
    raw, shape, (p, x, n) = old.load(name)
    graph = read(path.with_suffix(".json"))
    g = raw["g"]
    parent = old.model.apply(
        graph,
        shape,
        g,
        (p, x, n),
        np.load(path.with_suffix(".npy")),
        old.model.base.previous(raw["graph"]),
        old.model.registered()[0]["policy"],
    )
    if not n:
        return
    score = model.predict(old.model.context(p[:n], x[:n]), model.registered()[1])
    write(CAL / (uid + ".json"), dict(graph=parent, g=g, shape=raw["shape"]))
    np.savez(CAL / (uid + ".npz"), p=p[:n], x=x[:n], score=score)
    return uid


def calibration_cache():
    CAL.mkdir(exist_ok=True, parents=True)
    old_sig = read(old.RECORDS / "seal.json")["records"]
    tasks = [
        (uid, old_sig[uid], sig) for uid, sig in read(old.prior.BANK / "calibration.json").items()
    ]
    with ProcessPoolExecutor(5, initializer=initialise_runtime) as pool:
        done = [k for k in pool.map(calibrate_one, tasks, chunksize=8) if k]
    write(WORK / "development.json", dict(roofs=done, weights=model.registered()[0]["sha256"]))
    print(len(done), "calibration graphs", flush=True)


def calibration():
    from .terrace_rim_learning import reference_pairs
    from .valley_outlet_sources import OUT as ORIGINAL

    path = ORIGINAL / "calibration-annotations.jsonl.gz"
    data = read(WORK / "development.json")
    card = model.registered()[0]
    if digest(path) != card["calibration"]["source"] or data["weights"] != card["sha256"]:
        raise ValueError("Different calibration weights or source")
    with gzip.open(path) as f:
        refs = {
            c["id"]: np.asarray([t["points"] for t in c["valleys"]]).reshape(-1, 2, 2) * c["g"]
            for c in map(json.loads, f)
        }
    changes = defaultdict(Counter)
    for uid in data["roofs"]:
        r = read(CAL / (uid + ".json"))
        g = r["g"]
        b = r["graph"]
        shape = Polygon(r["shape"]["ring"], r["shape"]["holes"])
        with np.load(CAL / (uid + ".npz")) as a:
            result = model.apply(b, shape, g, a["p"], a["x"], a["score"])
        if b is result:
            continue
        group = result["valleyLayouts"]["method"]
        for key, graph in (("before", b), ("after", result)):
            lines = judge.metric_lines(old.model.base.previous(graph), g)
            hits = reference_pairs(lines, refs[uid])
            changes[group][key + "Drawn"] += len(lines)
            changes[group][key + "Reachable"] += int(hits.any(0).sum())
        changes[group]["roofs"] += 1
    print(changes, flush=True)
    write(OUT / "calibration.json", dict(graphs=len(data["roofs"]), changes=changes))


def fingerprint():
    return {
        **old.fingerprint(),
        **{
            p.name: digest(p)
            for p in (
                Path(model.__file__),
                model.MODEL.with_suffix(".npz"),
                model.MODEL.with_suffix(".json"),
                OUT / "sample.json",
            )
        },
        "freshParent": digest(FRESH / "graphs/seal.json"),
        "parent": digest(old.FROZEN / "seal.json"),
    }


def draw_one(job):
    part, row, sig = job
    uid = row["id"]
    fresh = part == "fresh"
    source = (FRESH / "graphs" if fresh else old.FROZEN) / (uid + ".json")
    photo = Path(row["image"]["path"])
    if digest(source) != sig or digest(photo) != row["image"]["sha256"]:
        raise ValueError("Changed source " + uid)
    saved = read(source)
    if saved["sha"] != row["image"]["sha256"]:
        raise ValueError("Image mismatch " + uid)
    with Image.open(photo) as im:
        view = im.convert("RGB")
        if fresh:
            g = row["metresPerPixel"]
            graph = saved["graph"]
            roof = Polygon(row["eave"]["ring"], row["eave"].get("holes", []))
        else:
            raw, roof, _ = old.load(old.prior.BANK / part / uid)
            g = raw["g"]
            graph = old.model.drawing(raw["graph"], view, roof, g)
            if compact(graph) != saved["after"]:
                raise ValueError("Parent drift " + uid)
        shape = old.model.base.first.active(roof, graph)
        result = model.revise(graph, view, shape, g)
    info = result.get("valleyLayouts", {})
    review = info.get("review", {})
    changes = [
        dict(kind="role to review", id=z["id"], points=z["points"])
        for z in graph["lines"]
        if z["id"] in review
    ]
    changes.extend(
        dict(kind="photographed valley", id=z["id"], points=z["points"])
        for z in result["lines"]
        if z.get("source") == "joint aerial layout" and z["kind"] == "valley"
    )
    if info and not changes:
        raise ValueError("Unexpected layout change")
    boundary = saved.get("boundary") if not fresh else graph.get("canopyEave")
    if uid in (common.GREEN, "edit-" + common.GREEN) and (changes or graph != result):
        raise ValueError("Protected corner changed")
    file = (NOVEL if fresh else FROZEN) / (uid + ".json")
    write(
        file,
        dict(
            id=uid,
            g=g,
            sha=saved["sha"],
            region=row["region"],
            before=compact(graph),
            after=compact(result),
            oldBoundary=boundary,
            boundary=boundary,
            changes=changes,
            layout=info,
            review=review,
            decision={} if changes else saved.get("decision", {}),
            error=graph.get("error"),
        ),
    )
    if info:
        write(
            WORK / "layouts" / (uid + ".json"),
            {
                k: result.get(k)
                for k in (
                    "valleyLayouts",
                    "lines",
                    "roofFaces",
                    "visibleSeams",
                    "apexes",
                    "faceAudit",
                )
            },
        )
    return fresh, uid, digest(file)


def splits():
    from .valley_outlet_sources import OUT as ORIGINAL

    sample = read(OUT / "sample.json")
    if digest(FRESH / "roster.json") != sample["rosterSha"]:
        raise ValueError("Sample changed")
    new = read(FRESH / "roster.json")
    eval_rows = [r for r, _ in common.evaluation()]
    extra = read(old.prior.data.WORK / "confirmation/roster.json")
    ids = {r["id"] for r in eval_rows + extra + new}
    photos = {r["image"]["sha256"] for r in eval_rows + extra + new}
    tiles = {r["tile"] for r in eval_rows + extra + new if r["region"] != "Mooroolbark"}
    if len(ids) != len(eval_rows + extra + new) or len(new) != 400:
        raise ValueError("Repeated roof")
    for split in ("train", "calibration"):
        with gzip.open(ORIGINAL / (split + "-annotations.jsonl.gz")) as fh:
            for z in map(json.loads, fh):
                if z["id"] in ids or z["sha"] in photos or z["tile"] in tiles:
                    raise ValueError("Development overlap")
    return eval_rows, extra, new


def freeze():
    for folder in (FROZEN, NOVEL, WORK / "layouts"):
        folder.mkdir(parents=True, exist_ok=True)
    code = fingerprint()
    parent = read(old.FROZEN / "seal.json")
    fresh = read(FRESH / "graphs/seal.json")
    if (
        parent["code"] != old.fingerprint()
        or fresh["code"] != parent["code"]
        or digest(old.FROZEN / "seal.json") != read(old.OUT / "comparison.json")["seal"]
    ):
        raise ValueError("Parent changed")
    sets = splits()
    jobs = [
        (part, r, (fresh if part == "fresh" else parent)["drawings"][r["id"]])
        for part, rows in zip(("test", "confirmation", "fresh"), sets, strict=True)
        for r in rows
    ]
    files = {False: {}, True: {}}
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        for i, (is_new, uid, sig) in enumerate(pool.map(draw_one, jobs, chunksize=4), 1):
            files[is_new][uid] = sig
            if i % 100 == 0:
                print(i, "drawings", flush=True)
    if code != fingerprint():
        raise ValueError("Inference changed")
    for is_new, folder in ((False, FROZEN), (True, NOVEL)):
        write(folder / "seal.json", dict(code=code, drawings=files[is_new]))
    print(len(jobs), "comparisons frozen", flush=True)


def aggregate(cases):
    result = dict(roofs=len(cases), changed=sum(bool(q["changes"]) for q in cases))
    for arm in ("before", "after"):
        total = Counter()
        for q in cases:
            total.update({k: v for k, v in q[arm]["score"].items() if k != "matchIndices"})
        result[arm] = {k: round(v, 4) for k, v in total.items()}
    return result


def score():
    shifts = read(old.prior.parent.ALIGNMENT)["roofs"]
    with (old.OUT / "skipped-valleys.csv").open() as f:
        skipped = list(csv.DictReader(f))
    goals = defaultdict(dict)
    for q in skipped:
        goals[q["id"]][int(q["reference"]) - 1] = q
    extra_roles = defaultdict(lambda: defaultdict(Counter))

    def audit_roles(group, pred, truth):
        for arm in ("before", "after"):
            for role in ("ridge", "hip"):
                paths = judge.metric_lines(
                    [v for v in pred[arm]["lines"] if v["kind"] == role], pred["g"]
                )
                s = judge.score(dict(valley=truth[role], ridge=[], hip=[]), paths, True)
                extra_roles[group + "-" + role][arm].update(
                    {k: v for k, v in s.items() if k != "matchIndices"}
                )

    def diagnostic(case, pred, answers, complete, groups):
        uid = case["id"]
        before, after = [set(case[k]["score"]["matchIndices"]) for k in ("before", "after")]
        case.pop("aligned", None)
        target = {i for i, q in goals.get(uid, {}).items() if q["result"] != "recovered"}
        conflict = False
        for j, q in goals.get(uid, {}).items():
            if (j in before) != (q["result"] == "recovered"):
                raise ValueError("Original target changed")
            conflict |= "no clear" in q["result"]
            q["after"] = "matched" if j in after else "miss"
            q["method"] = pred["layout"].get("method", "unchanged")
            q["review"] = q["review"].replace("model=valleychoices", "model=valleylayouts")
        case.update(
            oldBoundary=pred["oldBoundary"],
            layout=pred["layout"],
            conflict=conflict,
            roleReviews=pred["review"],
            newCandidates=sorted(target),
            noPair=[],
            recovered=sorted(after - before),
            lost=sorted(before - after),
        )
        if case["group"] == "survey":
            actual = surveyed(dict(id=uid, g=pred["g"]), judge.WORK / pred["region"])[0]
            audit_roles("survey", pred, actual)
            if conflict:
                groups["conflicts"].append(case)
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
        mode="valleylayouts",
        verify=fingerprint,
        supplement=diagnostic,
    )
    report = read(OUT / "comparison.json")
    seal = read(NOVEL / "seal.json")
    if seal["code"] != fingerprint():
        raise ValueError("Changed fresh inference")
    if any(
        digest(FRESH / key / "answers.json") != v["answers"]
        for key, v in read(OUT / "sample.json")["cities"].items()
    ):
        raise ValueError("Changed survey")
    fresh = []
    photos = {}
    failed = []
    with patch.object(judge, "WORK", FRESH):
        for row in splits()[2]:
            uid = row["id"]
            file = NOVEL / (uid + ".json")
            if digest(file) != seal["drawings"][uid]:
                raise ValueError("Fresh drawing changed")
            pred = read(file)
            if pred["error"]:
                failed.append(uid)
            photos[uid] = dict(region=row["region"], sha=pred["sha"])
            c = judge.format_case(row, pred, {}, {})
            truth = surveyed(dict(id=uid, g=pred["g"]), FRESH / row["region"])[0]
            audit_roles("fresh", pred, truth)
            before, after = [set(c[k]["score"]["matchIndices"]) for k in ("before", "after")]
            c.update(
                fresh=True,
                boundary=pred["boundary"],
                oldBoundary=pred["oldBoundary"],
                changes=pred["changes"],
                layout=pred["layout"],
                roleReviews=pred["review"],
                noPair=[],
                newCandidates=[],
                lost=sorted(before - after),
                recovered=sorted(after - before),
                withNomination=dict(score=c["after"]["score"]),
            )
            fresh.append(c)
    report["groups"]["fresh"] = aggregate(fresh)
    report.update(
        extraRoles=extra_roles,
        freshSeal=digest(NOVEL / "seal.json"),
        abstentions=failed,
        registrationSha256=digest(old.prior.parent.ALIGNMENT),
    )
    if not all("after" in q for q in skipped) or len(skipped) != 38:
        raise ValueError("Skipped list incomplete")
    with (OUT / "candidates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(skipped[0]))
        w.writeheader()
        w.writerows(sorted(skipped, key=lambda q: "no clear" not in q["result"]))
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        rows = list(map(json.loads, f)) + fresh
    report["recoveries"] = {
        label: dict(total=len(rr), matched=sum(q["after"] == "matched" for q in rr))
        for label, rr in [
            ("conflicts", [q for q in skipped if "no clear" in q["result"]]),
            ("prior", [q for q in skipped if q["result"] == "recovered"]),
            ("undrawn", [q for q in skipped if q["result"] != "recovered"]),
        ]
    }
    report["methods"] = {
        key: dict(Counter(q["layout"].get("method", "unchanged") for q in group))
        for key, group in [("fresh", fresh), ("repeat", [c for c in rows if not c.get("fresh")])]
    }
    data = "".join(json.dumps(c, allow_nan=False, separators=(",", ":")) + "\n" for c in rows)
    (OUT / "cases.jsonl.gz").write_bytes(gzip.compress(data.encode(), mtime=0))
    report["casesSha256"] = digest(OUT / "cases.jsonl.gz")
    judge.write_register(rows, destination=OUT, mode="valleylayouts")
    write(OUT / "fresh-index.json", photos)
    write(OUT / "comparison.json", report)
    print("fresh", report["groups"]["fresh"], report["recoveries"], report["methods"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(cache=calibration_cache, calibrate=calibration, draw=freeze, score=score)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()

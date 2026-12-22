"""Freeze blind drawings and suggestions, then compare with the original survey and human edits."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from shapely.geometry import Polygon

from .. import paired_valley_junctions as model
from . import check_valley_plane_context as previous
from .review_valley_colour_spans import CAMBRIDGE, FOCUS, compare_marks
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_paired_valley_junctions import OUT, WORK, initialise_runtime
from .train_wing_valley_spans import endpoint_gaps, survey_lines
from .valley_span_metrics import measure


def stamps():
    return dict(
        inference=digest(Path(model.__file__)),
        weights=digest(model.MODEL.with_suffix(".npz")),
        card=digest(model.MODEL.with_suffix(".json")),
        previous=previous.marks(),
        baseline=digest(previous.WORK / "predictions.jsonl"),
    )


def predict(task):
    row = task[0]
    prev = previous.prior.baseline.parent.previous
    g, views, raw, prep = prev.photographic_input(task)
    card = prev.trained()[0]
    old = prev.model.apply(raw, prep, g, card["policy"], card["weights"])
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    before = model.planes.revise(old, roof, g, views)
    bank = {}

    def capture(paths, scores, groups):
        file = WORK / "offers" / (row["id"] + ".npz")
        np.savez_compressed(file, paths=paths, scores=scores, groups=groups)
        bank["pool"] = digest(file)

    after = model.apply(before, roof, g, views, capture=capture)
    old_ids = {q["id"]: q for q in before["lines"]}
    new_ids = {q["id"]: q for q in after["lines"]}
    removable = {q["id"] for q in model.planes.candidates(before)}
    if any(new_ids.get(k) != q for k, q in old_ids.items() if k not in removable or k in new_ids):
        raise ValueError("An existing protected fold changed on " + row["id"])
    if any(before.get(k) != after.get(k) for k in ("apexes", "roofAttachments", "terraceSteps")):
        raise ValueError("Protected roof topology changed on " + row["id"])
    folds = {
        kind: {
            k: [q["points"] for q in graph["lines"] if q["kind"] == kind]
            for k, graph in (("before", before), ("after", after))
        }
        for kind in ("ridge", "hip")
    }
    trial = after.get("pairedValleyJunctions", {})
    return dict(
        id=row["id"],
        before=previous.prior.baseline.parent.eaves.valleys(before),
        after=previous.prior.baseline.parent.eaves.valleys(after),
        otherFolds=folds,
        changes=trial.get("changes", []),
        review=trial.get("review", []),
        candidates=trial.get("candidates", 0),
        **bank,
    )


def freeze():
    stamp = stamps()
    if stamp["baseline"] != read(previous.OUT / "comparison.json")["seal"]["predictions"]:
        raise ValueError("Changed baseline")
    if "outletCheck" not in model.registered()[0]:
        raise ValueError("Incomplete model card")
    old = {r["id"]: r for r in map(json.loads, (previous.WORK / "predictions.jsonl").open())}
    tmp = WORK / "predictions.tmp"
    (WORK / "offers").mkdir(parents=True, exist_ok=True)
    with tmp.open("w") as f, ProcessPoolExecutor(6, initializer=initialise_runtime) as ex:
        for i, r in enumerate(
            ex.map(predict, previous.prior.baseline.parent.eaves.replay_inputs(), chunksize=3), 1
        ):
            prior = old.pop(r["id"])
            if r["before"] != prior["after"] or any(
                v["before"] != prior["otherFolds"][k]["after"] for k, v in r["otherFolds"].items()
            ):
                raise ValueError("Previous drawing differs on " + r["id"])
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 400 == 0:
                print("Frozen", i, flush=True)
    if old or stamp != stamps():
        raise ValueError("Incomplete replay or changed model")
    target = WORK / "predictions.jsonl"
    tmp.replace(target)
    write(WORK / "seal.json", dict(**stamp, predictions=digest(target)))


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    seal = read(WORK / "seal.json")
    if any(seal.get(k) != v for k, v in stamps().items()):
        raise ValueError("Inference or the baseline changed since the predictions were frozen")
    if digest(WORK / "roster.json") != model.registered()[0]["roster"]:
        raise ValueError("Training or calibration roster changed")
    previous.prior.scoring.score(WORK, OUT, Path(model.__file__), previous.OUT)
    for src, dst in (
        ("predictions.jsonl", "predictions.jsonl.gz"),
        ("roster.json", "training-roofs.json.gz"),
    ):
        (OUT / dst).write_bytes(gzip.compress((WORK / src).read_bytes(), mtime=0))
    rows = {q["id"]: q for q in map(json.loads, (WORK / "predictions.jsonl").open())}
    stats = {}
    local = {}
    lost = []
    for r in previous.prior.baseline.parent.eaves.parent.population():
        g, key = r["metresPerPixel"], r["id"]
        q = rows[key]
        human = r["split"] == "human-evaluation"
        group = (
            "Mooroolbark"
            if human
            else "stepped"
            if previous.prior.baseline.parent.eaves.parent.stepped(r)
            else "controls"
        )
        count = stats.setdefault(group, Counter())
        ref = survey_lines(r, "valley")
        old, new = [np.asarray(q[k]).reshape(-1, 2, 2) * g for k in ("before", "after")]
        m, b = [measure(ref.tolist(), p.tolist()) for p in (new, old)]
        missing = sorted(set(range(len(ref))) - set(m["matches"]))
        suggestions = np.asarray([v["points"] for v in q["review"]]).reshape(-1, 2, 2) * g
        pro = measure(ref.tolist(), np.concatenate([new, suggestions]).tolist())
        count.update(
            roofs=1,
            missed=len(missing),
            suggested=len(suggestions),
            reviewRoofs=bool(len(suggestions)),
            additionalIfAllAccepted=len(pro["matches"]) - len(m["matches"]),
            drawn=sum(c["action"] == "draw" for c in q["changes"]),
            withdrawn=sum(c["action"] == "withdraw" for c in q["changes"]),
            previouslyMatchedLost=len(set(b["matches"]) - set(m["matches"])),
            coveredLengthLostM=max(0, b["coveredM"] - m["coveredM"]),
        )
        if b["coveredM"] - m["coveredM"] > 0.001 or set(b["matches"]) - set(m["matches"]):
            lost.append(dict(id=key, group=group, before=b, after=m))
        pool, score, groups = model.EMPTY, np.zeros(0), np.empty(0, int)
        if q.get("pool"):
            path = WORK / "offers" / (key + ".npz")
            if digest(path) != q["pool"]:
                raise ValueError("Unsealed candidate bank")
            with np.load(path) as d:
                pool, score, groups = d["paths"], d["scores"], d["groups"]
        ranks = []
        for i in missing:
            match = reference_pairs(pool, ref[i : i + 1]).ravel()
            if match.any():
                order = np.argsort(-score, kind="stable")
                rank = int(np.flatnonzero(match[order])[0]) + 1
                index = order[rank - 1]
                siblings = order[groups[order] == groups[index]]
                first = siblings[0]
                gap = endpoint_gaps(pool[index : index + 1], ref[i : i + 1])[0, 0]
                offered = reference_pairs(suggestions, ref[i : i + 1]).any()
                case = dict(
                    mark=i + 1,
                    rank=rank,
                    score=float(score[index]),
                    points=(pool[index] / g).tolist(),
                    endpointErrorM=float(gap),
                    shortlisted=bool(offered),
                    rankAtJunction=int(np.flatnonzero(siblings == index)[0] + 1),
                    offersAtJunction=len(siblings),
                    bestAtJunction=dict(
                        points=(pool[first] / g).tolist(),
                        score=float(score[first]),
                        endpointErrorM=float(
                            endpoint_gaps(pool[first : first + 1], ref[i : i + 1])[0, 0]
                        ),
                    ),
                )
                count["availableInNewPool"] += 1
            else:
                case = dict(mark=i + 1, rank=None, shortlisted=False)
            ranks.append(case)
        if human or key in (CAMBRIDGE, FOCUS):
            local[key] = dict(
                source=r["image"]["sha256"],
                marks=compare_marks(r, q),
                misses=ranks,
                review=q["review"],
                before=b,
                after=m,
            )
    write(OUT / "review.json", dict(groups=stats, local=local, lost=lost))
    print("Review suggestions", stats, flush=True)


def live():
    previous.prior.live("valleyplanes", "pairedvalleys", OUT)
    path = OUT / "scene-regressions.json"
    checks = read(path)
    scene, roof = "house-25822", "4fa078ff5ac6a8d4"
    frozen = next(
        q for q in map(json.loads, (WORK / "predictions.jsonl").open()) if q["id"] == roof
    )
    version = read(Path("data/scenes") / scene / "latest.json")["model_signature"]
    modes = {}
    for arm, mode in (("before", "valleyplanes"), ("after", "pairedvalleys")):
        query = urlencode(dict(id=scene, object=roof, version=version, valleyChecks=mode))
        with urlopen(
            "http://127.0.0.1:3008/api/scenes/roof-network?" + query, timeout=180
        ) as response:
            drawing = json.load(response)["modelRetrace"]
        if previous.prior.baseline.parent.eaves.valleys(drawing) != frozen[arm]:
            raise ValueError("Live Greenville drawing differs from the frozen result")
        modes[arm] = len(frozen[arm])
        if arm == "after":
            trial = drawing["pairedValleyJunctions"]
            if (
                trial["weights"] != model.registered()[0]["weights"]
                or trial["review"] != frozen["review"]
            ):
                raise ValueError("Live Greenville weights or shortlisted suggestions differ")
    checks["greenville"] = dict(
        scene=scene, object=roof, drawn=modes, weights=model.registered()[0]["weights"]
    )
    write(path, checks)


if __name__ == "__main__":
    initialise_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["freeze", "audit", "both", "live"], default="both", nargs="?")
    stage = ap.parse_args().stage
    if stage in ("freeze", "both"):
        freeze()
    if stage in ("audit", "both"):
        audit()
    if stage == "live":
        live()

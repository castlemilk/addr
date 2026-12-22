"""Replay the automatic models on frozen aerials, then compare their lines with independent references."""

import argparse
import gzip
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import cv2
from shapely.geometry import Polygon

from .. import valley_colour_spans as model
from . import check_colour_edge_junctions as baseline
from . import check_wing_crest_contacts as scoring
from .small_eave_returns import digest, read, write
from .train_valley_colour_spans import OUT, WORK


def prediction(task):
    cv2.setNumThreads(1)
    row = task[0]
    g, views, raw, prepared = baseline.parent.previous.photographic_input(task)
    raw_model = baseline.parent.previous.trained()[0]
    graph = baseline.parent.previous.model.apply(
        raw, prepared, g, raw_model["policy"], raw_model["weights"]
    )
    outline = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    before, after = model.compare(graph, outline, g, views)
    folds = {
        k: {
            a: [q["points"] for q in d["lines"] if q["kind"] == k]
            for a, d in (("before", before), ("after", after))
        }
        for k in ("ridge", "hip")
    }
    if any(v["before"] != v["after"] for v in folds.values()):
        raise ValueError("A non-valley changed on " + row["id"])
    protected = {q["id"]: q["points"] for q in before["lines"] if model.wings.protected(q)}
    if any(
        protected[q["id"]] != q["points"] for q in after["lines"] if q["id"] in protected
    ) or not protected.keys() <= {q["id"] for q in after["lines"]}:
        raise ValueError("An anchored junction moved on " + row["id"])
    return dict(
        id=row["id"],
        before=baseline.parent.eaves.valleys(before),
        after=baseline.parent.eaves.valleys(after),
        changes=after.get("valleyColourSpans", {}).get("changes", []),
        otherFolds=folds,
    )


def stamps():
    return dict(
        inference=digest(Path(model.__file__)),
        weights=digest(model.MODEL.with_suffix(".npz")),
        policy=digest(model.MODEL.with_suffix(".json")),
        stops=digest(model.MODEL.with_name(model.MODEL.name + "-photo.npz")),
        stopPolicy=digest(model.MODEL.with_name(model.MODEL.name + "-photo.json")),
        retention=digest(model.MODEL.with_name(model.MODEL.name + "-retention.npz")),
        retentionPolicy=digest(model.MODEL.with_name(model.MODEL.name + "-retention.json")),
        photoAgreement=digest(model.MODEL.with_name(model.MODEL.name + "-agreement.json")),
        sharedPolicy=digest(model.MODEL.with_name(model.MODEL.name + "-shared.json")),
        baseline=digest(baseline.WORK / "predictions.jsonl"),
        parent=baseline.stamps(),
    )


def freeze():
    stamp = stamps()
    published = read(baseline.OUT / "comparison.json")["seal"]
    if stamp["baseline"] != published["predictions"]:
        raise ValueError("Earlier drawings changed")
    prior = {r["id"]: r for r in map(json.loads, (baseline.WORK / "predictions.jsonl").open())}
    path = WORK / "predictions.jsonl"
    tmp = path.with_suffix(".tmp")
    with ProcessPoolExecutor(7) as pool, tmp.open("w") as f:
        for i, r in enumerate(
            pool.map(prediction, baseline.parent.eaves.replay_inputs(), chunksize=2), 1
        ):
            old = prior.pop(r["id"])
            if old["after"] != r["before"] or any(
                v["before"] != old["otherFolds"][k]["after"] for k, v in r["otherFolds"].items()
            ):
                raise ValueError("The earlier model failed exact replay on " + r["id"])
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 400 == 0:
                print("Frozen", i, flush=True)
    if prior or stamps() != stamp:
        raise ValueError("Incomplete or mixed run")
    tmp.replace(path)
    write(WORK / "seal.json", dict(**stamp, predictions=digest(path)))


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    scoring.score(WORK, OUT, Path(model.__file__), baseline.OUT)
    for src, dst in (
        (WORK / "predictions.jsonl", OUT / "predictions.jsonl.gz"),
        (WORK / "photo-roster.json", OUT / "training-roofs.json.gz"),
    ):
        with (
            src.open("rb") as f,
            dst.open("wb") as outf,
            gzip.GzipFile(fileobj=outf, mode="wb", mtime=0) as z,
        ):
            shutil.copyfileobj(f, z)


def live(before_mode="colourjunctions", after_mode="colourspans", output=OUT):
    original = read(baseline.OUT / "scene-regressions.json")

    def fetch(job):
        key, mode = job
        old = original[key]
        signature = read(Path("data/scenes") / old["scene"] / "latest.json")["model_signature"]
        url = "http://127.0.0.1:3008/api/scenes/roof-network?" + urlencode(
            dict(id=old["scene"], object=old["object"], version=signature, valleyChecks=mode)
        )
        with urlopen(url, timeout=180) as f:
            return job, json.load(f)["modelRetrace"]

    with ThreadPoolExecutor(3) as pool:
        cases = dict(
            pool.map(
                fetch,
                [(key, mode) for key in original for mode in (before_mode, after_mode)],
            )
        )
    out = {}
    for key, old in original.items():
        a, b = (cases[key, m] for m in (before_mode, after_mode))
        same = {k: a[k] == b[k] for k in ("lines", "roofFaces", "roofAttachments")}
        item = dict(scene=old["scene"], object=old["object"], identical=same)
        if "valleyPlaneContext" in b:
            item["valleyPlaneContext"] = b["valleyPlaneContext"]
        if key == "cambridge":
            for d in (a, b):
                matches = [
                    q
                    for q in d["lines"]
                    if q["kind"] == "valley"
                    and baseline.previous.key(q["points"]) == baseline.previous.key(old["points"])
                ]
                if len(matches) != 1 or len(matches[0]["points"]) != 2:
                    raise ValueError("The straight Cambridge line moved")
            item.update(points=old["points"], lengthM=old["lengthM"])
        elif not all(same.values()):
            raise ValueError("Sweetland changed")
        out[key] = item
    output.mkdir(exist_ok=True, parents=True)
    write(output / "scene-regressions.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["both", "freeze", "audit", "live"])
    stage = p.parse_args().stage
    if stage in ("both", "freeze"):
        freeze()
    if stage in ("both", "audit"):
        audit()
    if stage == "live":
        live()

"""Preserve the individually judged training candidates and known regressions with their source geometry."""

import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import roof_flat_square
from . import notched_surface_trial as trial
from . import notched_template_lines as training
from .notched_surface_corpus import checksum, encoded, load_split
from .small_eave_returns import digest, read

FOCUS = {"E463084E", "4AC15963", "8533AACC", "1388BC90", "8ED97DD7", "3C23AE8F", "DA10B693"}


@lru_cache(maxsize=3)
def annotations(split):
    manifest = read(trial.WORK / "corpus.json")
    return {r["id"]: r for r in load_split(manifest, split)}


def candidate_rows(input_job):
    part, job = input_job
    group, _, r = job
    uid = r["id"]
    if part in ("train", "calibration"):
        cache_file = (
            trial.WORK / "lines" / ("fit" if part == "train" else "calibrate") / (uid + ".npz")
        )
        with np.load(cache_file, allow_pickle=False) as features:
            if not features["ok"]:
                return None
            cached = features["match"], features["protected"]
        graph = trial.graph_v1(job)
        split = part
    else:
        graph = read(trial.baseline_file(job))
        cached = None
        split = "regression" if group == "original" else "test"
    annotation = annotations(split)[uid]
    lines = graph["lines"]
    paths = np.array([line["points"] for line in lines])
    matched, possible = training.labels(paths, lines, annotation["internalLines"], r["g"])
    if cached is not None and not (
        np.array_equal(matched, cached[0]) and np.array_equal(possible, cached[1])
    ):
        raise ValueError(f"Source drawing and training supervision disagree on {uid}")
    return dict(
        id=uid,
        split=split,
        group=group,
        photoSha256=r["photo"],
        eave=annotation["eave"],
        surveyMeshSha256=annotation["survey"]["sourceMeshSha256"],
        metresPerPixel=r["g"],
        coordinates="source pixels",
        singlePlane=annotation["singlePlane"],
        lines=[
            dict(
                kind=line["kind"],
                points=line["points"],
                source=line.get("source"),
                label="typed survey match"
                if m
                else "partial or differently typed survey support"
                if possible_match
                else "false crease on a surveyed single plane"
                if annotation["singlePlane"]
                else "no survey match",
            )
            for line, m, possible_match in zip(lines, matched, possible, strict=True)
        ],
    )


def publish():
    corpus = read(trial.WORK / "corpus.json")
    manifest = dict(
        schema=1,
        corpus=corpus["version"],
        parentWeightsSha256=roof_flat_square.registered()[0]["weightsSha256"],
        splits={},
    )
    work = {
        "train": trial.training(),
        "calibration": trial.prior.learning(trial.prior.CALIBRATE),
        "evaluation-examples": (j for j in trial.evaluation() if j[2]["id"][3:11] in FOCUS),
    }
    root = trial.CORPUS / "candidate-annotations"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp, ProcessPoolExecutor(6) as pool:
        stage = Path(tmp) / "examples"
        stage.mkdir()
        for part, jobs in work.items():
            rows = [
                r for r in pool.map(candidate_rows, [(part, j) for j in jobs], chunksize=3) if r
            ]
            file = stage / (part + ".jsonl")
            counts = Counter()
            with file.open("wb") as stream:
                for r in sorted(rows, key=lambda r: r["id"]):
                    stream.write(encoded(r))
                    counts.update(q["label"] for q in r["lines"])
            manifest["splits"][part] = dict(
                file=file.name,
                sha256=digest(file),
                roofs=len(rows),
                lines=sum(counts.values()),
                labels=dict(sorted(counts.items())),
            )
        token = checksum(encoded(manifest))[:16]
        manifest["version"] = token
        (stage / "manifest.json").write_bytes(encoded(manifest))
        dest = root / token
        if not dest.exists():
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
        if read(dest / "manifest.json") != manifest or any(
            digest(dest / x["file"]) != x["sha256"] for x in manifest["splits"].values()
        ):
            raise ValueError("Published candidate annotations differ")
    (trial.WORK / "examples.json").write_bytes(encoded(manifest))
    print(token, {k: (v["roofs"], v["lines"]) for k, v in manifest["splits"].items()}, flush=True)


if __name__ == "__main__":
    publish()
    os._exit(0)

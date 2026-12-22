"""Publish the new survey annotations alongside their original captures and the previous corpus."""

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from . import terrace_rim_trial as trial
from .notched_surface_corpus import checksum, encoded, load_split, swiss
from .small_eave_returns import digest, read


def extra_rows(file):
    with file.open() as stream:
        return list(map(json.loads, stream))


def publish():
    locked = read(trial.WORK / "frozen.json")
    parent = read(trial.BASE_CORPUS)
    root = trial.previous.CORPUS
    jobs = [*trial.previous.prior.rows(trial.FRESH), *trial.previous.prior.rows(trial.CONFIRM)]
    held = {r["id"]: r for r in locked["drawings"] if r["group"] in (trial.FRESH, trial.CONFIRM)}
    if set(held) != {j[2]["id"] for j in jobs}:
        raise ValueError("Missing blind predictions")
    for _, _, r in jobs:
        expected = r["pair"]["sha256"] if r["pair"]["accepted"] else None
        if (r["photo"], expected) != (held[r["id"]]["photo"], held[r["id"]]["pairedPhoto"]):
            raise ValueError("Fresh image identity mismatch")
    first = extra_rows(trial.WORK / "train-extension.jsonl")
    second = extra_rows(trial.WORK / "selector-training.jsonl")
    new = [swiss(job, "test") for job in jobs]
    owners = {}
    image_owners = {}
    splits = {}
    run_stages = {}
    counter = Counter()
    catalogue = read(trial.BASE_CORPUS.with_name("sources.json"))
    for tile, src in trial.samples.bank.source_sets().items():
        if tile in (*trial.TILES, *trial.CONFIRM_TILES) and tile not in catalogue:
            catalogue[tile] = {
                k: v
                for k, v in src.items()
                if k in ("primary", "second", "survey", "year", "secondYear")
            }
    with tempfile.TemporaryDirectory(dir=root) as d:
        tmp = Path(d) / "snapshot"
        tmp.mkdir()
        all_test = set()
        for role in parent["splits"]:
            rows = list(load_split(parent, role))
            if role == "train":
                rows.extend([*first, *second])
            if role == "test":
                rows.extend(new)
            rows.sort(key=lambda r: r["id"])
            path = tmp / (role + ".jsonl")
            counts = Counter()
            with path.open("wb") as out:
                for r in rows:
                    if r["id"] in owners or role != r["split"]:
                        raise ValueError("Duplicate physical building or split mismatch")
                    owners[r["id"]] = role
                    counts.update(q["kind"] for q in r["internalLines"])
                    stage = (
                        (
                            "line selector"
                            if r["group"] == "terrace selector extension"
                            else "image and span training"
                        )
                        if role == "train"
                        else role
                    )
                    if role in ("regression", "human-evaluation", "test"):
                        all_test.add(r["id"])
                    if r.get("survey") and r["spatialGroup"] not in catalogue:
                        raise ValueError("Missing tile provenance")
                    for v in (r["image"], r.get("registeredPhoto")):
                        if v and image_owners.setdefault(v["sha256"], stage) != stage:
                            raise ValueError("Capture reused between model stages")
                    if role == "train":
                        run_stages.setdefault(stage, []).append(r["id"])
                    counter[(role, stage)] += 1
                    out.write(encoded(r))
            splits[role] = dict(
                file=path.name,
                sha256=digest(path),
                roofs=len(rows),
                singlePlane=sum(r["singlePlane"] is True for r in rows),
                markedLines=sum(counts.values()),
                lineTypes=dict(counts),
            )
        if all_test != {r["id"] for r in locked["drawings"]}:
            raise ValueError("Missing or extra evaluation building")
        src = tmp / "sources.json"
        src.write_bytes(encoded(catalogue))
        stages = tmp / "training-stages.json"
        stages.write_bytes(encoded({k: sorted(v) for k, v in run_stages.items()}))
        record = dict(
            schema=2,
            cohort="roof-surfaces",
            parent=parent["version"],
            sourcesSha256=digest(src),
            splits=splits,
            roofs=len(owners),
            imageCount=len(image_owners),
            imageBank=parent["imageBank"],
            trainRosterSha256=digest(stages),
            trainingStages={k: len(v) for k, v in run_stages.items()},
            freshGroup=trial.FRESH,
            confirmationGroup=trial.CONFIRM,
        )
        record["version"] = checksum(encoded(record))[:16]
        (tmp / "manifest.json").write_bytes(encoded(record))
        target = root / record["version"]
        hashes = {p.name: digest(p) for p in tmp.iterdir()}
        if not target.exists():
            tmp.rename(target)
        if any(digest(target / f) != v for f, v in hashes.items()):
            raise ValueError("Published corpus differs")
    (trial.WORK / "corpus.json").write_bytes(encoded(record))
    print(
        "corpus",
        record["version"],
        {k: v["roofs"] for k, v in splits.items()},
        "added steps",
        [
            sum(q["kind"] == "terrace-step" for r in a for q in r["internalLines"])
            for a in (first, second, new)
        ],
        flush=True,
    )
    return record


if __name__ == "__main__":
    publish()
    os._exit(0)

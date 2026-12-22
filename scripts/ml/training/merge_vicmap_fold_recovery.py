"""Apply the frozen learned additions to the previous local drawing without moving existing folds."""

import json
from pathlib import Path

import numpy as np

from .. import vicmap_junction_folds as junction
from . import mooroolbark_vicmap_corpus as corpus
from . import predict_vicmap_long_folds as previous
from . import recover_skipped_vicmap_folds as recovery
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from .fieldwork_native_fold_check import OUT

PARENT = corpus.SURVEY.parent / "runs" / "806a9a70141929b5"


def extend(base, learned, metres_per_pixel):
    result = list(base)
    paths = [np.asarray(line["points"]) for line in base]
    additions = sorted(
        (line for line in learned if line.get("source") == "learned native fold addition"),
        key=lambda line: -line["score"],
    )
    for line in additions:
        path = np.asarray(line["points"])
        if not any(junction.conflicts(path, other, metres_per_pixel) for other in paths):
            result.append(line)
            paths.append(path)
    return result


def files():
    return dict(
        drawings=OUT / "carry-drawings.jsonl",
        additions=OUT / "addition-seal.json",
        previous=PARENT / "sealed-drawings.jsonl",
        source=Path(__file__),
    )


def freeze():
    if json.loads((OUT / "addition-seal.json").read_bytes()) != {
        k: old.sha(p) for k, p in recovery.frozen().items()
    }:
        raise ValueError("Recovery inputs changed")
    path = files()["previous"]
    if old.sha(path) != json.loads((PARENT / "manifest.json").read_bytes())["files"][path.name]:
        raise ValueError("Previous local drawings changed")
    local = {r["id"]: r for r in corpus.records(path) if r["arm"] == "vicmap"}
    joined = {r["id"]: r for _, r in train.prepared()["check"]}
    results = []
    for row in corpus.records(OUT / "addition-drawings.jsonl"):
        if row["arm"] != "recovery":
            continue
        uid = row["id"]
        if uid not in local:
            if row["role"] != "added-check":
                raise ValueError("Missing a previous benchmark drawing")
            fresh = previous.predict(joined[uid])
            local[uid] = dict(chip=fresh["chipSha256"], lines=fresh["lines"])
        if local[uid]["chip"] != row["chip"]:
            raise ValueError("Inconsistent native imagery")
        results.append(
            dict(
                row, arm="local-recovery", lines=extend(local[uid]["lines"], row["lines"], row["g"])
            )
        )
    if set(joined) != {r["id"] for r in results} or len(joined) != len(results):
        raise ValueError("Incomplete blind inference")
    corpus.jsonl(OUT / "carry-drawings.jsonl", results)
    corpus.save(OUT / "carry-seal.json", {k: old.sha(p) for k, p in files().items()})
    print("Frozen additive local drawings:", len(results), flush=True)


if __name__ == "__main__":
    freeze()

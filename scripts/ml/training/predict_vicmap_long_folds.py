"""Draw the experimental Vicmap roof lines for an archived Mooroolbark record."""

import argparse
import json

import cv2

from .. import vicmap_long_folds as model
from . import evaluate_vicmap_long_folds as evaluation
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_junction_folds as base
from . import train_vicmap_long_folds as train
from .audit_vicmap_long_folds import OUT


def predict(record):
    cv2.setNumThreads(1)
    saved = corpus.WORK / "baseline" / (record["id"] + ".json")
    if not saved.exists():
        trial.draw(record, arm="swiss")
    card = json.loads((OUT / "policy.json").read_bytes())
    if card["trainingSha"] != base.sha(OUT / "training.json"):
        raise ValueError("Policy and trained weights differ")
    # This role reads image and eave evidence only. It emits no training segments.
    observation = train.observation("predict", record)
    if observation["truth"].size or observation["count"] != len(observation["paths"]):
        raise ValueError("Inference received annotation geometry")
    prob, quality = evaluation.predicted(observation, "vicmap")
    lines = model.decode(
        json.loads(observation["prior"]),
        observation["paths"],
        prob,
        quality,
        observation["g"],
        card["policy"],
        observation["route"],
    )
    return dict(
        id=record["id"],
        coordinates="native Vicmap chip pixels",
        chipSha256=record["chipSha256"],
        metresPerPixel=record["g"],
        tileBounds=record["bounds"],
        model=base.sha(OUT / "vicmap-weights.npz"),
        lines=lines,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id", help="Archived roof ID or property identifier")
    a = p.parse_args()
    rows = corpus.records(base.parent("corpus.jsonl"))
    row = next((r for r in rows if r["id"] == a.id or r.get("pfi") == a.id), None)
    if row is None:
        p.error("No archived roof has that identifier")
    print(json.dumps(predict(row), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

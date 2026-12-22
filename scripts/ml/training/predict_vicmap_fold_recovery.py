"""Draw experimental roof folds on one archived Vicmap chip using the fitted model weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import calibrate_vicmap_review_drawing as review
from . import learn_vicmap_crossings as crossing
from . import merge_vicmap_fold_recovery as merge
from . import mooroolbark_vicmap_corpus as corpus
from . import predict_vicmap_long_folds as previous
from . import rank_vicmap_fold_vectors as first
from . import recover_skipped_vicmap_folds as recovery
from . import train_vicmap_junction_folds as old
from .fieldwork_native_fold_check import OUT

MODES = (
    "crossing",
    "crossing-guarded",
    "local-recovery",
    "recovery",
    "recovery-guarded",
    "review",
    "review-bounded",
)


def predict(row, mode="crossing"):
    if mode not in MODES:
        raise ValueError(f"Unknown drawing mode {mode!r}")
    first_card = json.loads((OUT / "vector-policy.json").read_bytes())
    card = json.loads((OUT / "addition-policy.json").read_bytes())
    stage = OUT / "vector-weights.npz"
    final = OUT / "addition-weights.npz"
    if (
        first_card["weights"]["sha256"] != old.sha(stage)
        or first_card["engine"] != old.sha(Path(first.vectors.__file__))
        or first_card["trainer"] != old.sha(Path(first.__file__))
        or card["weights"]["sha256"] != old.sha(final)
        or card["source"] != old.sha(Path(recovery.model.__file__))
        or card["trainer"] != old.sha(Path(recovery.__file__))
    ):
        raise ValueError("Inconsistent trained weights or decoder")
    role = "predict"
    first.make_maps([(role, row)])
    first.materialize((role, role, row))
    a = recovery.load(recovery.observation((role, role, row, stage)))
    ps = a["paths"]
    if len(a["truth"]) or int(a["count"]) != len(ps):
        raise ValueError("Reference geometry present at inference")
    g = float(a["g"])
    weights_sha = card["weights"]["sha256"]
    if mode.startswith(("crossing", "review")):
        crosscard = json.loads((OUT / "crossing-policy.json").read_bytes())
        weights_path = OUT / "crossing-weights.npz"
        weights_sha = crosscard["training"]["sha256"]
        if old.sha(weights_path) != weights_sha or crosscard["source"] != old.sha(
            Path(crossing.__file__)
        ):
            raise ValueError("Crossing weights differ from the calibrated model")
        base = previous.predict(row)["lines"]
        choices = crossing.opportunities(a, base)
        with np.load(weights_path, allow_pickle=False) as weights:
            confidence = crossing.margins(choices, weights)
        graph = dict(g=g, base=base, choices=choices)
        if mode.startswith("review"):
            policy = json.loads((OUT / "review-policy.json").read_bytes())
            if (
                policy["source"] != old.sha(Path(review.__file__))
                or policy["baseWeights"] != weights_sha
            ):
                raise ValueError("Review policy differs from the trained model")
            ls = review.draw(
                graph, confidence, policy["bounded" if mode == "review-bounded" else "selected"]
            )
        else:
            ls = crossing.edit(
                graph,
                confidence,
                crosscard["guarded" if mode == "crossing-guarded" else "selected"],
            )
    else:
        p, q, s = recovery.predicted(a["x"], a["surface"], final)
        base = json.loads(str(a["prior"]))
        policy = card["guarded"] if mode == "recovery-guarded" else card["selected"]
        ls = recovery.model.draw(base, ps, p, q, g, s, card["options"][policy])
        if mode == "local-recovery":
            ls = merge.extend(previous.predict(row)["lines"], ls, g)
    return dict(
        id=row["id"],
        chipSha256=row["chipSha256"],
        metresPerPixel=g,
        tileBounds=row["bounds"],
        coordinates="native Vicmap chip pixels",
        mode=mode,
        weights=weights_sha,
        lines=ls,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id", help="Archived roof identifier")
    p.add_argument(
        "--mode",
        choices=MODES,
        default="crossing",
    )
    args = p.parse_args()
    row = next((r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == args.id), None)
    if row is None:
        p.error("Unknown Vicmap roof")
    print(json.dumps(predict(row, args.mode), allow_nan=False))

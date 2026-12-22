"""Enroll additional flat, stepped and pitched survey roofs inside the ranker's training area."""

from collections import Counter

from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as vectors
from . import train_vicmap_fold_field as train
from .fieldwork_native_fold_check import OUT
from .fit_mooroolbark_vicmap import seed


def roster():
    groups = train.prepared()
    used = {r["id"] for rows in groups.values() for _, r in rows}
    cells = {r["spatialGroup"] for k, r in groups["rank"] if k.startswith("ch-")}
    rows = [
        r
        for r in corpus.records(corpus.SURVEY / "train.jsonl")
        if r["source"] == "Swiss roof survey" and r["id"] not in used and r["spatialGroup"] in cells
    ]
    ordered = sorted(rows, key=lambda r: seed("false-crease/" + r["id"]))

    def family(r):
        if not any(a["kind"] in ("ridge", "hip", "valley") for a in r["internalLines"]):
            return "no-fold"
        return r["roofFamily"]

    picked = []
    for f, n in [("no-fold", 29), ("pitched", 33), ("mixed", 31), ("low", 12)]:
        picked.extend([r for r in ordered if family(r) == f][:n])
    corpus.save(
        OUT / "rank-replay.json",
        dict(
            regions=sorted(cells),
            roofs=[r["id"] for r in picked],
            byFamily=dict(Counter(family(r) for r in picked)),
        ),
    )
    return [("ch-replay", r) for r in picked]


if __name__ == "__main__":
    jobs = roster()
    vectors.build(jobs, "rank", 6)
    print("Prepared additional survey controls", len(jobs), flush=True)

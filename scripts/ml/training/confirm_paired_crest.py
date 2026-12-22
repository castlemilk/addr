"""Score the originally selected two-end model on the same final independent confirmation batch."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from . import evaluate_crest_fragment_merge as second
from . import evaluate_merged_crest as first

OUT = first.OUT / "paired-confirmation"


def binding():
    sha = first.model.whole.sha
    return dict(
        first=sha(first.OUT / "seal.json"),
        native=sha(first.OUT / "extension-photos.json"),
        eligible=sha(first.OUT / "extension-eligibility.json"),
        failures=sha(first.OUT / "extension-upstream-failures.json"),
        freshBaseline=sha(first.data.WORK / "extension-parent.jsonl"),
        drawings=sha(OUT / "drawings.jsonl"),
    )


def frozen():
    first.frozen()
    if first.old.read(OUT / "seal.json") != binding():
        raise ValueError("Terminal-only confirmation changed")


def freeze():
    first.frozen()
    existing = list(first.old.corpus.records(first.OUT / "drawings.jsonl"))
    native = first.data.photos("extension")
    base = first.parent_rows(second.SPLITS)
    reg = first.old.read(first.data.roofs.OUT / "enrollment.json")
    used = {r["id"] for r in existing} | {r["id"] for k in ("train", "dev") for r in reg[k]}
    chips = {r["chip"] for r in existing} | {r["chip"] for k in ("train", "dev") for r in reg[k]}
    jobs = []
    for r in native:
        b = base[r["id"]]
        if r["id"] in used or b["chip"] in chips:
            raise ValueError("Confirmation not independent")
        used.add(r["id"])
        chips.add(b["chip"])
        jobs.append(("extension", first.data.roofs.ROLE, r, b))
    with ProcessPoolExecutor(5) as workers:
        more = list(workers.map(first.draw, jobs, chunksize=3))
    OUT.mkdir(exist_ok=True)
    first.old.corpus.jsonl(OUT / "drawings.jsonl", existing + more)
    first.old.corpus.save(OUT / "seal.json", binding())
    print("Sealed", len(jobs), "additional paired-end drawings", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    if p.parse_args().stage == "freeze":
        freeze()
    else:
        first.score(OUT, second.SPLITS, frozen)

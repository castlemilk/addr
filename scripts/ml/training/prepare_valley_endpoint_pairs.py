"""Pair surveyed training valleys with real model proposals leaving the same endpoint."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..scene_training import atomic_json
from . import collect_wing_axes as samples
from . import confirm_wing_guard as trial
from .prepare_parallel_folds import saved

OUT = trial.OUT / "valley-endpoint-training.json"


def pairs(record, truth, g):
    labels = record["data"]["valley"]
    options = labels["candidates"]
    if not options:
        return []
    lines = np.asarray([opt["points"] for opt in options])
    negatives = [
        i for i, matched in enumerate(labels["matches"]) if not matched and labels["knownFalse"][i]
    ]
    if not negatives:
        return []
    examples = []
    used = set()
    for mark, ref in enumerate(np.asarray(truth["valley"])):
        # Either end of an undirected valley can be the shared corner.
        best = None
        for target in (ref, ref[::-1]):
            for ix in negatives:
                if ix in used:
                    continue
                candidate = lines[ix]
                distances = np.linalg.norm(candidate - target[0], axis=1) * g
                near = int(np.argmin(distances))
                shared = distances[near]
                if shared > 0.75:
                    continue
                gap = np.linalg.norm(candidate[1 - near] - target[1]) * g
                a, b = target[1] - target[0], candidate[1 - near] - candidate[near]
                cosine = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
                if gap < 1 or cosine < np.cos(np.radians(55)):
                    continue
                ranking = (gap, shared, ix)
                if best is None or ranking < best[0]:
                    best = ranking, target, candidate[[near, 1 - near]]
        if best is None:
            continue
        (gap, shared, ix), target, alternative = best
        used.add(ix)
        hits = [i for i, matches in enumerate(labels["matches"]) if mark in matches]
        examples.append(
            dict(
                surveyedValley=target.tolist(),
                competingProposal=alternative.tolist(),
                nearEndpointGapM=round(float(shared), 3),
                otherEndpointGapM=round(float(gap), 3),
                matchingProposals=[lines[i].tolist() for i in hits],
            )
        )
    return examples


def block(job):
    split, (tile, region), part = job
    records = {
        r["id"]: r
        for r in saved(samples.folder() / f"{split}-{tile}-{region}-{part}.json.gz")
        if r["data"]["valley"]["marks"] and r["data"]["valley"]["candidates"]
    }
    result = []
    for uid, image, roof, g, truth, _ in samples.development((tile, region), split, part):
        if uid not in records:
            continue
        row = records[uid]
        cases = pairs(row, truth, g)
        if not cases:
            continue
        if row["photo"] != samples.prior.old.data.cases.data.input_hash(image, roof, g):
            raise ValueError(f"Source photograph or footprint changed for {uid}")
        result.append(
            dict(id=uid, tile=tile, inputHash=row["photo"], metresPerPixel=g, pairs=cases)
        )
    return result


def build():
    jobs = [job for job in samples.jobs("train") if job[1][1] == "bern"]
    with ProcessPoolExecutor(6, initializer=samples.init) as pool:
        roofs = sorted((r for batch in pool.map(block, jobs) for r in batch), key=lambda r: r["id"])
    roster = samples.prior.old.read(samples.OUT / "training.json")["roster"]
    train = {uid for city, uid in roster["train"] if city == "Bern"}
    valid = {uid for city, uid in roster["validation"] if city == "Bern"}
    ids = {r["id"] for r in roofs}
    if len(ids) != len(roofs) or not ids.issubset(train) or ids & valid:
        raise ValueError("Endpoint pair pack crosses development splits or repeats roofs")
    cases = [case for r in roofs for case in r["pairs"]]
    counts = dict(
        roofs=len(roofs),
        pairs=len(cases),
        noMatchingProposal=sum(not c["matchingProposals"] for c in cases),
    )
    atomic_json(
        OUT,
        dict(
            split="train",
            source="Bern surveyed folds",
            coordinateFrame="native survey tile pixels",
            counts=counts,
            roofs=roofs,
        ),
    )
    print(counts, flush=True)


if __name__ == "__main__":
    build()

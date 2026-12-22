"""Replay the frozen photo-only model on the geographic Bern and Christchurch test split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from .. import roof_valley_weights as model
from ..scene_training import atomic_json
from . import edit_valley_weights as edit
from . import evaluate_fold_junctions as benchmark
from . import score_valley_weights as score
from .prepare_parallel_folds import compressed


@cache
def development_ids():
    train = benchmark.read(edit.FIT)["ids"]
    validation = benchmark.read(edit.CHOSEN)["validation"]
    return set(map(tuple, train + validation))


def run_tile(job):
    cv2.setNumThreads(1)
    region = "Bern" if job[1].endswith("bern") else "Christchurch"
    rows = []
    for uid, photo, roof, g, refs, classify in edit.cases(job):
        if edit.stable((region, uid)) % 5:
            continue
        if (region, uid) in development_ids():
            raise ValueError("An aerial test roof was used to fit or select this version")
        graph = model.parent.parent.parent.predict(photo, roof, g)
        spans = model.parent.parent.apply(photo, roof, g, graph)
        before = model.parent.apply(photo, roof, g, spans, original=photo)
        after = model.apply(photo, roof, g, before)
        row = dict(region=region, area=job[0], id=uid)
        reference = classify if classify is not None else lambda p: np.zeros(len(p), int)
        for tier, a, b in (
            ("automatic", before, after),
            ("review", before["reviewCrests"], after["reviewCrests"]),
        ):
            old = benchmark.measure(refs, a["lines"], g, reference)
            changed = b["valleyWeightEdits"]
            new = benchmark.measure(refs, b["lines"], g, reference) if changed else old
            row[tier] = dict(baseline=old, editedWeights=new, edits=changed)
        rows.append(row)
    print(region, job[0], len(rows), flush=True)
    return rows


def run(workers):
    card, _ = model.release_weights(model.REGISTRATION)
    weights = model.file_hash(model.REGISTRATION)
    main = benchmark.read(edit.REPORT / "scores.json")
    if main["model"] != weights or card["fit"] != model.file_hash(edit.FIT):
        raise ValueError("The supplementary replay requires the evaluated frozen weights")
    jobs = sorted(edit.jobs("test"))
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for tile in pool.map(run_tile, jobs) for r in tile]
    if len({(r["region"], r["id"]) for r in rows}) != len(rows):
        raise ValueError("Repeated roof on the aerial test split")
    groups = {}
    for region in sorted({r["region"] for r in rows}):
        group = [r for r in rows if r["region"] == region]
        summary = dict(roofs=len(group), areas=len({r["area"] for r in group}))
        for tier in score.TIERS:
            result = dict(changed=sum(bool(r[tier]["edits"]) for r in group))
            for version in ("baseline", "editedWeights"):
                result[version] = {
                    k: {
                        m: round(sum(r[tier][version][k][m] for r in group), 5)
                        for m in score.METRICS
                    }
                    for k in benchmark.cases.KINDS
                }
            summary[tier] = result
        groups[region] = summary
    document = edit.REPORT / "photo-replay-per-roof.json.gz"
    compressed(document, rows)
    atomic_json(
        edit.REPORT / "photo-replay.json",
        dict(
            model=weights,
            ledger=model.file_hash(document),
            sampling="The same one-in-five deterministic ID sample used for aerial validation, across every historical test tile.",
            groups=groups,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args().workers)

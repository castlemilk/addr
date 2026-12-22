"""Export still-incomplete training-only strokes using predictions made with their tile left out."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from types import SimpleNamespace

import numpy as np

from ..scene_training import atomic_json
from . import fit_full_valley_lines as fit
from . import valley_span_metrics as metric
from .prepare_parallel_folds import compressed, saved


@cache
def scored_roofs(group="outOfTile"):
    return {r["id"]: r for r in saved(fit.WORK / "scored-development.json.gz")[group]}


def diagnosed(job):
    split, (tile, area), part = job
    rows = []
    cfg, _ = fit.model.registered()
    frames = (
        fit.training_extension(tile, part)
        if split == "additional"
        else fit.train.dev.development((tile, area), split, part)
    )
    calibration = split == "validation"
    pool = scored_roofs("validation" if calibration else "outOfTile")
    metrics = np.zeros(7)
    changed = 0
    seen = []
    for uid, im, roof, g, refs, _ in frames:
        if uid not in pool or (split == "train" and uid not in fit.pack()):
            continue
        seen.append(uid)
        raw = pool[uid]["ranked"]
        base, key = fit.run.batch.previous(uid, im, roof, g)
        scored = [{**q, "score": q["scores"][cfg["scoreModes"][q["family"]]]} for q in raw]
        after = fit.model.draw(SimpleNamespace(graph=base, outline=roof, g=g), scored, cfg["rules"])
        truth = np.asarray(refs["valley"]).reshape(-1, 2, 2) * g
        pred = [
            (np.asarray(q["points"]) * g).tolist() for q in after["lines"] if q["kind"] == "valley"
        ]
        if after["valleySpanChanges"]:
            old = [
                (np.asarray(q["points"]) * g).tolist()
                for q in base["lines"]
                if q["kind"] == "valley"
            ]
            metrics += metric.delta(
                metric.measure(truth.tolist(), old), metric.measure(truth.tolist(), pred)
            )
            changed += 1
        if calibration:
            continue
        paired = dict(metric.line_match_pairs(truth.tolist(), pred))
        whole = set(metric.measure(truth.tolist(), pred)["whole"])
        candidates = [(np.asarray(q["points"]) * g).tolist() for q in raw]
        _, directions, _ = fit.model.directions(np.asarray(candidates).reshape(-1, 2, 2))
        for i, p in enumerate(truth):
            if i in whole:
                continue
            reference = p.tolist()
            line = pred[paired[i]] if i in paired else None
            matches = metric.line_match_pairs([reference], candidates)
            # One-to-one matching would choose a single line by overlap. Test
            # every viable orientation to distinguish a usable target from fragments.
            axis, _ = fit.model.continuity.unit(p)
            complete = np.flatnonzero(abs(directions @ axis) >= np.cos(np.deg2rad(10)))
            full = [j for j in complete if metric.measure([reference], [candidates[j]])["whole"]]
            reason = (
                "full route available"
                if full
                else "partial route only"
                if matches
                else "no matching route"
            )
            rows.append(
                dict(
                    roof=uid,
                    tile=tile,
                    reference=i,
                    metresPerPixel=g,
                    input=key,
                    status="partial line" if line is not None else "missed",
                    search=reason,
                    referenceM=reference,
                    crossFittedLineM=line,
                    bestCandidateM=candidates[full[0]]
                    if full
                    else candidates[matches[0][1]]
                    if matches
                    else None,
                )
            )
    return split, rows, metrics, changed, seen


if __name__ == "__main__":
    with ProcessPoolExecutor(6, initializer=fit.train.dev.init) as pool:
        batches = list(
            pool.map(
                diagnosed, [*fit.jobs("train"), *fit.jobs("additional"), *fit.jobs("validation")]
            )
        )
    rows = [r for _, block, _, _, _ in batches for r in block]
    for key, splits in (("outOfTile", ("train", "additional")), ("validation", ("validation",))):
        expected = set(scored_roofs(key))
        seen = [uid for split, _, _, _, ids in batches if split in splits for uid in ids]
        if set(seen) != expected or len(seen) != len(expected):
            raise ValueError("A development roof was duplicated or missing")
    if len(rows) != len({(r["roof"], r["reference"]) for r in rows}):
        raise ValueError("A training mark was duplicated")
    path = fit.OUT / "training-line-gaps.json.gz"
    compressed(path, rows)
    summary = dict(
        trainingRoofs=len(scored_roofs()),
        roofsWithGaps=len({r["roof"] for r in rows}),
        lines=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        search=dict(Counter(r["search"] for r in rows)),
        checkpoint=fit.digest(fit.model.CARD),
        examples=fit.digest(path),
        measuredDevelopment={
            key: dict(
                changed=sum(n for split, _, _, n, _ in batches if split in splits),
                delta=np.sum(
                    [values for split, _, values, _, _ in batches if split in splits], axis=0
                )
                .round(4)
                .tolist(),
            )
            for key, splits in (
                ("outOfTile", ("train", "additional")),
                ("validation", ("validation",)),
            )
        },
    )
    atomic_json(fit.OUT / "training-line-gaps-summary.json", summary)
    print(summary, flush=True)

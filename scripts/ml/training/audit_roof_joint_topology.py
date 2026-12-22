"""Separate developmental repair examples from losses in the sealed test drawings."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..scene_training import atomic_json
from . import evaluate_roof_joint_topology as run
from . import fit_roof_joint_topology as fit
from .prepare_parallel_folds import compressed, saved


def training_repairs():
    train, _, _ = fit.read()
    rows = []
    counts = Counter()
    for r in train:
        metric = np.asarray(r["metrics"])
        hits, drawn, marked = metric[:, :, 0], metric[:, :, 1], metric[:, :, 2]
        if not marked[0, 3]:
            continue
        lost = np.where(hits[:, 3] < hits[0, 3])[0]
        missing = max(0, int(marked[0, 3] - hits[:, 3].max()))
        # Counts are paired within the same roof. These are native survey labels
        # from the fitting set. The 697 evaluation roofs never enter this file.
        alternatives = []
        for i in lost:
            extra_hips = (drawn[i, 2] - hits[i, 2]) - (drawn[0, 2] - hits[0, 2])
            if hits[i, 0] > hits[0, 0] or hits[i, 4] > hits[0, 4] or extra_hips > 0:
                alternatives.append(
                    dict(
                        option=int(i),
                        family=r["families"][i],
                        valleyMatchesLost=int(hits[0, 3] - hits[i, 3]),
                        valleyChangeM=round(metric[i, 3, 3] - metric[0, 3, 3], 2),
                        faceMatchChange=int(hits[i, 0] - hits[0, 0]),
                        apexMatchChange=int(hits[i, 4] - hits[0, 4]),
                        falseHipChange=int(extra_hips),
                    )
                )
        if missing or alternatives:
            rows.append(
                dict(
                    roof=r["id"],
                    markedValleys=int(marked[0, 3]),
                    previousMatches=int(hits[0, 3]),
                    minimumValleysMissedByAnySingleLayout=missing,
                    conflictingAlternatives=alternatives,
                )
            )
            counts["roofsWithUnresolvedValleys"] += bool(missing)
            counts["roofsWithConflictingAlternatives"] += bool(alternatives)
            counts["conflictingAlternatives"] += len(alternatives)
    compressed(run.OUT / "training-repairs.json.gz", rows)
    return dict(trainingRoofs=len(train), repairRoofs=len(rows), **counts)


def failures(job):
    (area, t), cases = job
    records = []
    with run.roster.context(area) as key:
        for uid, _, _, g, refs, _, _ in run.first.references(key, t):
            if uid not in cases:
                continue
            old, graph, lost, gained = cases[uid]
            for state, ids, layer in (("lost", lost, graph), ("recovered", gained, old)):
                if not ids:
                    continue
                faces = run.first.first.ref_faces(layer)
                edges = [p * g for _, _, p in run.model.physical.segment.fold_spans(faces, g)]
                typed = {
                    k: [np.asarray(q["points"]) * g for q in layer["lines"] if q["kind"] == k]
                    for k in ("ridge", "hip", "valley")
                }
                for idx in ids:
                    target = np.asarray(refs["valley"][idx]) * g
                    compatible = [
                        k
                        for k, lines in typed.items()
                        if run.first.old.metric.line_match_pairs([target], lines)
                    ]
                    if compatible:
                        reason = (
                            "one-to-one assignment"
                            if "valley" in compatible
                            else "boundary drawn as " + " or ".join(compatible)
                        )
                    elif run.first.old.metric.line_match_pairs([target], edges):
                        reason = "boundary present without matching fold type"
                    else:
                        reason = "no single matching face boundary"
                    records.append(
                        dict(
                            roof=uid,
                            panel=area,
                            reference=idx,
                            state=state,
                            reason=reason,
                            lengthM=round(np.linalg.norm(target[1] - target[0]), 3),
                            points=refs["valley"][idx],
                        )
                    )
    return records


def main():
    run.verify()
    training = training_repairs()
    by_id = {r["id"]: r for r in saved(run.OUT / "drawings.json.gz")}
    groups = defaultdict(dict)
    for r in saved(run.OUT / "scores.json.gz"):
        a, b = [set(r[v]["valley"]["matches"]) for v in (run.BASE, run.NEW)]
        if a != b:
            uid = r["id"]
            groups[r["panel"], r["tile"]][uid] = (
                by_id[uid][run.BASE],
                by_id[uid][run.NEW],
                sorted(a - b),
                sorted(b - a),
            )
    with ProcessPoolExecutor(4, initializer=run.first.old.run.train.dev.init) as pool:
        rows = [r for group in pool.map(failures, groups.items()) for r in group]
    if len(rows) != sum(len(v[2]) + len(v[3]) for f in groups.values() for v in f.values()):
        raise ValueError("A changed reference was missed in the audit")
    atomic_json(
        run.OUT / "valley-audit.json",
        dict(
            training=training,
            testChanges=rows,
            losses=dict(Counter(r["reason"] for r in rows if r["state"] == "lost")),
            recoveries=dict(Counter(r["reason"] for r in rows if r["state"] == "recovered")),
        ),
    )
    print(training, dict(Counter((r["state"], r["reason"]) for r in rows)), flush=True)


if __name__ == "__main__":
    main()

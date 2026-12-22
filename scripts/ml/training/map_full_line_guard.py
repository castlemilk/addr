"""Run the protected checkpoint on the same complete Mooroolbark address roster."""

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

from .. import valley_full_line_guard as guard
from ..scene_training import atomic_json
from . import evaluate_full_line_guard as study
from .prepare_parallel_folds import compressed, saved
from .report_valley_endpoint_drawing import url

prior = study.earlier


@cache
def known():
    return {(r["tile"], r["pfi"], r["id"]): r for r in saved(prior.OUT / "mapped-drawings.json.gz")}


def trace(job):
    rs = []
    for uid, im, roof, g, info in prior.run.batch.inputs(job):
        old = known()[job[1], info["pfi"], uid]
        row = dict(
            address=info["address"],
            property=info["pfi"],
            scene=job[1],
            roof=uid,
            status=old["status"],
            source=info["source"],
            viewer=url(job[1], uid, "valleyguard"),
        )
        if roof is not None:
            base, key = prior.run.batch.previous(uid, im, roof, g)
            if key != old["input"]:
                raise ValueError("Suburb input changed")
            raw = prior.run.options(uid, im, roof, g, base, key)
            graph = guard.compute(im, roof, g, base, raw)
            valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
            changes = graph["valleySpanChanges"]
            row.update(
                input=key,
                changes=changes,
                firstChanges=old["changes"],
                **{
                    study.V[0]: old[study.V[0]],
                    study.V[1]: old[study.V[1]],
                    study.V[2]: dict(
                        valleys=len(valleys),
                        metres=round(
                            sum(guard.parent.LineString(q["points"]).length * g for q in valleys), 4
                        ),
                        faces=len(graph["roofFaces"]),
                    ),
                },
            )
        rs.append(row)
    return rs


if __name__ == "__main__":
    with ProcessPoolExecutor(8, initializer=prior.run.train.dev.init) as pool:
        rows = [r for group in pool.map(trace, prior.run.batch.jobs("mapped")) for r in group]
    if len(rows) != len(known()) or {(r["scene"], r["property"], r["roof"]) for r in rows} != set(
        known()
    ):
        raise ValueError("Mapped roster differs")
    drawn = [r for r in rows if r["status"] == "drawn"]
    dest = study.OUT / "mapped-drawings.json.gz"
    compressed(dest, rows)

    def shape(changes):
        return [(c["id"], c["points"]) for c in changes]

    stats = dict(
        addresses=len(rows),
        drawn=len(drawn),
        changed=sum(bool(r["changes"]) for r in drawn),
        changedVsV35=sum(shape(r["changes"]) != shape(r["firstChanges"]) for r in drawn),
        withheld=sum(bool(r["firstChanges"]) and not r["changes"] for r in drawn),
        actions=dict(Counter(q["family"] for r in drawn for q in r["changes"])),
        drawings=guard.parent.earlier.digest(dest),
        model=guard.parent.earlier.digest(guard.CARD),
        **{
            v: {k: round(sum(r[v][k] for r in drawn), 4) for k in ("valleys", "metres", "faces")}
            for v in study.V
        },
    )
    atomic_json(study.OUT / "mapped-summary.json", stats)
    with (study.OUT / "mooroolbark-addresses.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "address",
                "scene",
                "roof",
                "viewer",
                "status",
                "action",
                "v33.2 metres",
                "v35 metres",
                "v35.1 metres",
            ]
        )
        for r in sorted(rows, key=lambda q: q["address"]):
            w.writerow(
                [
                    r["address"],
                    r["scene"],
                    r["roof"],
                    r["viewer"],
                    r["status"],
                    ",".join(q["family"] for q in r.get("changes", [])),
                    *(r.get(v, {}).get("metres") for v in study.V),
                ]
            )
    print(stats, flush=True)

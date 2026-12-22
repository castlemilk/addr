"""Reproduce v30.1 and v31 valley scores on the exact homes used for the new face release."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..scene_training import atomic_json
from . import audit_roof_face_candidates as audit
from .prepare_parallel_folds import saved

run = audit.release
OUT = run.OUT
METRICS = ("marked", "matched", "missed", "contradicted", "unconfirmed", "coveredM", "markedM")


def batch(job):
    tag, city, tile = job
    complete = (
        {ob["id"]: checked for _, _, ob, _, checked, _ in run.old.human.human_cases(Path("data"))}
        if tag == "human"
        else {}
    )
    rows = []
    for uid, im, roof, g, ref in audit.references(job):
        freeze = run.draws()[tag, city, uid]
        parent = run.old.data.parent_graph(uid, city, im, roof, g)["automatic"]
        known = run.old.drawings().get(("human", city, uid)) if tag == "human" else None
        if known and known["versions"]["v30.1"]["automatic"]["lines"] != parent["lines"]:
            raise ValueError("Historical human benchmark drawing did not reproduce")
        if run.old.data.cases.data.input_hash(im, roof, g) != freeze["input"]:
            raise ValueError("Earlier comparison uses a different image or roof")
        judge = None
        if city == "Christchurch":
            source = saved(run.REFS)["rows"][uid]
            judge = run.old.prior.first.survey_truth(freeze, source, run.panel)[4].classify
        for version, graph in (
            ("v30.1", parent),
            ("v31", freeze["v31"]),
            ("v32.1", freeze["v32_1"]),
        ):
            val = run.first.measure_folds(ref, graph, g, complete.get(uid, city == "Bern"), judge)[
                "valley"
            ]
            rows.append(
                dict(
                    panel=tag, city=city, roof=uid, version=version, **{k: val[k] for k in METRICS}
                )
            )
    return rows


def main():
    jobs = [j for j in run.jobs() if j[0] in ("human", "confirmation")]
    with ProcessPoolExecutor(7) as ex:
        rows = [r for b in ex.map(batch, jobs) for r in b]
    previous = {(r["panel"], r["region"], r["id"]): r for r in saved(OUT / "per-roof.json.gz")}
    for r in rows:
        key = r["panel"], r["city"], r["roof"]
        if r["version"] != "v30.1" and any(
            r[k] != previous[key][r["version"]]["valley"][k] for k in METRICS
        ):
            raise ValueError("Prior comparison does not reproduce the release")
    with (OUT / "valleys-three-versions.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for tag, city in sorted({(r["panel"], r["city"]) for r in rows}):
        groups[tag + " " + city] = {
            v: {
                k: round(
                    sum(
                        r[k]
                        for r in rows
                        if (r["panel"], r["city"], r["version"]) == (tag, city, v)
                    ),
                    4,
                )
                for k in METRICS
            }
            for v in ("v30.1", "v31", "v32.1")
        }
    atomic_json(
        OUT / "valleys-three-versions.json",
        dict(
            olderModel=run.old.digest(run.old.data.model.REGISTRATION),
            release=run.old.digest(run.SEAL),
            panels=groups,
        ),
    )
    print(groups, flush=True)


if __name__ == "__main__":
    main()

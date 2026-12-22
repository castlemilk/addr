"""Confirm the final decision on an additional batch of previously unused survey photos."""

import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import canopy_eave_cases as cases
from . import evaluate_photographed_eave as judge

OUT = cases.OUT / "confirmation"


def confirm():
    judge.frozen()
    trial = cases.old
    reg = trial.read(cases.OUT / "enrollment.json")
    known = [r for rows in reg.values() for r in rows] + trial.read(
        cases.bound(cases.PARENT, "paired-end/exposed-end-controls.json")
    )["photos"]
    ids = {r["id"] for r in known}
    chips = {r["chip"] for r in known}
    cells = {r["cell"] for r in reg["fresh"]}
    source = cases.corpus.records(cases.corpus.SURVEY / "test.jsonl")
    pool = [
        r
        for r in source
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and trial.roofs.sources.viable(r)
    ]
    photos = []
    for cell in sorted(cells):
        n = 0
        for r in trial.roofs.source.order(
            [r for r in pool if r["spatialGroup"] == cell], "last-ridge-eave/"
        ):
            if r["id"] in ids or r["image"]["sha256"] in chips:
                continue
            row = trial.roofs.sources.survey_row(r)
            photos.append(("ch-eave-confirm", row))
            ids.add(r["id"])
            chips.add(r["image"]["sha256"])
            n += 1
            if n == 3:
                break
    enrollment = [
        dict(id=r["id"], cell=r["spatialGroup"], chip=r["image"]["sha256"]) for _, r in photos
    ]
    if (OUT / "enrollment.json").exists() and trial.read(OUT / "enrollment.json") != enrollment:
        raise ValueError("New confirmation changed")
    trial.corpus.save(OUT / "enrollment.json", enrollment)
    trial.roofs.source.vectors.make_maps(photos)
    with ProcessPoolExecutor(6) as workers:
        list(workers.map(trial.fit.prepared, photos, chunksize=2))
    with ProcessPoolExecutor(6) as workers:
        prior = list(workers.map(cases.control, photos, chunksize=2))
    with ProcessPoolExecutor(6) as workers:
        drawings = list(
            workers.map(
                judge.render,
                [(k, r, p["row"]) for (k, r), p in zip(photos, prior, strict=True)],
                chunksize=2,
            )
        )
    trial.corpus.jsonl(OUT / "drawings.jsonl", drawings)
    trial.corpus.save(
        OUT / "seal.json",
        dict(
            eligibility=judge.learn.sha(OUT / "enrollment.json"),
            model=judge.bindings(),
            drawings=judge.learn.sha(OUT / "drawings.jsonl"),
        ),
    )
    # Only the judge sees the surveyed folds after these drawings are fixed.
    refs = judge.judge.references(photos)
    metrics = defaultdict(list)
    ridge = defaultdict(list)
    per = []
    for r in drawings:
        role, marks, complete = refs[r["id"]]
        if role != "ch-eave-confirm" or not complete:
            raise ValueError("Incomplete validation roof")
        for arm in ("before", "after"):
            typed, total = trial.earlier.ends.moves.first.score(marks, True, r[arm], r["g"])
            metrics[arm].extend(
                [*typed.values(), dict(markedNonfoldHits=total["markedNonfoldHits"])]
            )
            ridge[arm].append(typed["ridge"])
            per.append(dict(id=r["id"], arm=arm, **total))
    for dest, data in (("scores.json", metrics), ("ridges.json", ridge)):
        trial.corpus.save(OUT / dest, {k: judge.accumulated(v) for k, v in data.items()})
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per[0])
        w.writeheader()
        w.writerows(per)
    byid = {r["id"]: r for r in source}
    with ProcessPoolExecutor(6) as workers:
        rows = list(
            workers.map(
                judge.learn.extract, [(k, byid[r["id"]], "fresh") for k, r in photos], chunksize=2
            )
        )
    m, d = judge.resolve.measure(rows)
    trial.corpus.save(OUT / "stress.json", dict(roofs=len(rows), groups=m))
    trial.corpus.jsonl(OUT / "tips.jsonl", d)
    print(len(drawings), "additional survey roofs", trial.read(OUT / "scores.json"), flush=True)


if __name__ == "__main__":
    confirm()

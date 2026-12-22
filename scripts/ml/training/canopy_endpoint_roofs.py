"""Register a fresh photographic benchmark and reconstruct the frozen predictor inputs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import canopy_eave_cases as cases
from . import evaluate_photographed_eave as parent

old = cases.old
OUT = Path("docs/mooroolbark-residential/vicmap-canopy-endpoint-selection")
WORK = Path(".run/vicmap-canopy-endpoint-selection")
PARENT = cases.PARENT.parent / "65dee2c9fdf90f00"


def known(name):
    return old.read(cases.bound(PARENT, name))


def fresh_inputs():
    reg = known("enrollment.json")
    seen = [r for part in reg.values() for r in part] + known("confirmation/enrollment.json")
    seen += old.read(cases.bound(cases.PARENT, "paired-end/exposed-end-controls.json"))["photos"]
    ids, chips = {r["id"] for r in seen}, {r["chip"] for r in seen}
    banned = {r["cell"] for key in ("train", "dev") for r in reg[key]}
    source = [
        old.roofs.sources.survey_row(r)
        for r in cases.corpus.records(cases.corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] not in banned
        and old.roofs.sources.viable(r)
    ]
    selected = []
    for cell in sorted({r["spatialGroup"] for r in source}):
        n = 0
        for r in old.roofs.source.order(
            [r for r in source if r["spatialGroup"] == cell], "whole-wing-ridge/"
        ):
            if r["id"] in ids or r["image"]["sha256"] in chips:
                continue
            selected.append(("ch-canopy-selection-fresh", r))
            ids.add(r["id"])
            chips.add(r["image"]["sha256"])
            n += 1
            if n == 12:
                break
    return selected


def baseline(job):
    role, r = job
    prior = cases.control(job)["row"]
    return dict(
        id=r["id"],
        chip=prior["chip"],
        g=prior["g"],
        raw=prior["before"],
        previous=parent.render((role, r, prior))["after"],
    )


def prepare():
    photos = fresh_inputs()
    registration = [
        dict(id=r["id"], chip=r["image"]["sha256"], cell=r["spatialGroup"]) for _, r in photos
    ]
    dest = OUT / "fresh-roofs.json"
    if dest.exists() and old.read(dest) != registration:
        raise ValueError("New roof enrollment changed")
    cases.corpus.save(dest, registration)
    print("New unaltered photographs registered:", len(photos), flush=True)
    old.roofs.source.vectors.make_maps(photos)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(old.fit.prepared, photos, chunksize=2))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(baseline, photos, chunksize=2))
    cases.corpus.jsonl(WORK / "fresh-baseline.jsonl", rows)
    print("Prior model complete", len(rows), flush=True)


if __name__ == "__main__":
    prepare()

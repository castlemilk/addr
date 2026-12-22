"""Enroll independent confirmation roofs and development roofs for valley attachments."""

import json
from concurrent.futures import ProcessPoolExecutor

from . import mooroolbark_vicmap_corpus as corpus
from . import vicmap_junction_sources as sources
from . import vicmap_valley_conflict_data as data
from .vicmap_valley_conflict_data import OUT


def extra():
    sets = data.roster()
    existing = [q for group in sets.values() for q in group]
    taken = {r["id"] for _, r in existing}
    fingerprints = {data.vectors.chip(k, r) for k, r in existing}
    feat_cells = {r["spatialGroup"] for k, r in sets["dev"] if k.startswith("ch-")}
    check_cells = {r["spatialGroup"] for k, r in sets["fresh"]}

    def choose(source, cells, role, limit):
        possible = [
            r
            for r in corpus.records(corpus.SURVEY / (source + ".jsonl"))
            if r["id"] not in taken
            and r["image"]["sha256"] not in fingerprints
            and r["spatialGroup"] in cells
            and sources.viable(r)
            and r["source"] == "Swiss roof survey"
        ]
        rows = []
        for cell in sorted(cells):
            ordered = data.order(
                [r for r in possible if r["spatialGroup"] == cell], "attachment/" + role + "/"
            )
            for r in ordered[:limit]:
                taken.add(r["id"])
                fingerprints.add(r["image"]["sha256"])
                rows.append((role, r if source == "train" else sources.survey_row(r)))
        return rows

    return choose("train", feat_cells, "ch-attachment-dev", 20), choose(
        "test", check_cells, "ch-attachment-fresh", 5
    )


def prepare():
    dev, check = extra()
    value = {
        k: [
            dict(id=r["id"], cell=r["spatialGroup"], chip=data.vectors.chip(role, r))
            for role, r in rows
        ]
        for k, rows in [("dev", dev), ("check", check)]
    }
    enrollment = OUT / "attachment-enrollment.json"
    if enrollment.exists() and json.loads(enrollment.read_bytes()) != value:
        raise ValueError("Additional roster changed")
    corpus.save(enrollment, value)
    jobs = [(k, sources.survey_row(r)) for k, r in dev + check]
    data.vectors.make_maps(jobs)
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(data.materialize, jobs))
    print("Additional development and confirmation roofs", len(dev), len(check), flush=True)


if __name__ == "__main__":
    prepare()

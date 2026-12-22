"""Freeze separate training, development and confirmation roofs for the native fold reranker."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import guard_vicmap_valley_span as parent_model
from . import mooroolbark_vicmap_corpus as corpus
from . import vicmap_junction_sources as sources
from . import vicmap_valley_conflict_data as source

OUT = Path("docs/mooroolbark-residential/vicmap-fold-rescue")
WORK = Path(".run/vicmap-fold-rescue")
PARENT = source.PARENT.parent / "46cccc20dedc9109"


@lru_cache(maxsize=1)
def roster():
    earlier = source.roster()
    dev, second = parent_model.solver.additional.extra()
    historic = earlier["check"] + earlier["fresh"] + second + parent_model.new_roofs()
    groups = dict(fit=earlier["fit"], dev=earlier["dev"] + dev, historic=historic)
    enrolled = [row for group in groups.values() for row in group]
    ids = {r["id"] for _, r in enrolled}
    photos = {source.vectors.chip(k, r) for k, r in enrolled}
    cells = {r["spatialGroup"] for k, r in earlier["fresh"]}
    possible = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in ids
        and r["image"]["sha256"] not in photos
        and sources.viable(r)
    ]
    groups["fresh"] = []
    for cell in sorted(cells):
        rows = source.order(
            [r for r in possible if r["spatialGroup"] == cell], "fold-rescue-confirmation/"
        )
        for r in rows[:4]:
            groups["fresh"].append(("ch-rescue-fresh", sources.survey_row(r)))
    splits = [groups["fit"], groups["dev"], historic + groups["fresh"]]
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            if (
                {r["id"] for _, r in a} & {r["id"] for _, r in b}
                or {source.vectors.chip(k, r) for k, r in a}
                & {source.vectors.chip(k, r) for k, r in b}
                or {r["spatialGroup"] for k, r in a if k.startswith("ch-")}
                & {r["spatialGroup"] for k, r in b if k.startswith("ch-")}
            ):
                raise ValueError("Roof, image or survey cell occurs in different splits")
    if len({r["id"] for _, r in enrolled + groups["fresh"]}) != len(enrolled) + len(
        groups["fresh"]
    ):
        raise ValueError("Repeated roof within a split")
    return groups


def enroll():
    groups = roster()
    entries = {
        name: [
            dict(
                id=r["id"],
                role=k,
                chip=source.vectors.chip(k, r),
                cell=r.get("cell", r.get("spatialGroup")),
            )
            for k, r in group
        ]
        for name, group in groups.items()
    }
    dest = OUT / "enrollment.json"
    if dest.exists() and json.loads(dest.read_bytes()) != entries:
        raise ValueError("Registered split changed")
    corpus.save(dest, entries)
    return groups


@lru_cache(maxsize=1)
def archived():
    return {
        r["id"]: r
        for r in corpus.records(sources.bound(PARENT, "span-drawings.jsonl"))
        if r["arm"] == "guarded"
    }


def baseline(k, row, raw):
    fixed = archived().get(row["id"])
    if fixed is not None:
        if fixed["chip"] != raw["chip"] or fixed["role"] != k:
            raise ValueError("Wrong frozen control")
        return fixed["lines"]
    phase = parent_model.solver.render(k, sources.survey_row(row), raw)
    rule = parent_model.card()
    return parent_model.protect(
        dict(phase, g=raw["g"]), raw["previous"], rule["options"][rule["selected"]]
    )["lines"]


if __name__ == "__main__":
    groups = enroll()
    fresh = groups["fresh"]
    source.vectors.make_maps(fresh)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(source.materialize, fresh))
    print({name: len(rows) for name, rows in groups.items()}, flush=True)

"""Register independent roof cohorts and reconstruct the previous native drawings without test marks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2

from . import check_vicmap_junction_edits as junction_gate
from . import draw_vicmap_junction_ends as junction
from . import draw_vicmap_ridge_overlap as parent_model
from . import draw_vicmap_ridge_stops as pilot
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as vectors
from . import train_vicmap_fold_field as field
from . import vicmap_junction_sources as sources
from .fit_mooroolbark_vicmap import seed

OUT = Path("docs/mooroolbark-residential/vicmap-valley-conflicts")
WORK = Path(".run/vicmap-valley-conflicts")
PARENT = sources.PARENT.parent / "15e7d55e4128587c"


def order(rows, key):
    return sorted(rows, key=lambda r: seed(key + r["id"]))


@lru_cache(maxsize=1)
def roster():
    fit, dev, oldchecks, last32 = pilot.roster()
    checks = oldchecks + last32 + parent_model.fresh()
    known = {r["id"] for k, r in fit + dev + checks}
    dev_cells = {r["spatialGroup"] for k, r in dev if k.startswith("ch-")}
    blocked = dev_cells | {r["spatialGroup"] for k, r in fit if k.startswith("ch-")}
    # Choose the fresh confirmation by roof ID within spatially held-out regions, without inspecting folds.
    possible = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["id"] not in known
        and r["spatialGroup"] not in blocked
        and sources.viable(r)
    ]
    fresh = []
    for cell in sorted({r["spatialGroup"] for r in possible}):
        chosen = order([r for r in possible if r["spatialGroup"] == cell], "compound-confirm/")[:6]
        fresh.extend(("ch-compound-fresh", sources.survey_row(r)) for r in chosen)
    pool = [
        r
        for r in corpus.records(corpus.SURVEY / "train.jsonl")
        if r["id"] not in known and r["spatialGroup"] in dev_cells and sources.viable(r)
    ]
    # These extra training-split roofs are for development only. Their survey cells are absent from fitting and confirmation.
    for with_valley, n in [(True, 38), (False, 24)]:
        cases = [
            r for r in pool if any(v["kind"] == "valley" for v in r["internalLines"]) == with_valley
        ]
        dev.extend(("ch-compound-dev", r) for r in order(cases, "compound-dev/")[:n])
    geos = [r for k, r in fit if k.startswith("ch-")]
    genuine = {r["id"] for r in geos if any(v["kind"] == "valley" for v in r["internalLines"])}
    controls = {
        r["id"]
        for r in order([r for r in geos if r["id"] not in genuine], "compound-flat-fit/")[:110]
    }
    training = [(k, r) for k, r in fit if not k.startswith("ch-") or r["id"] in genuine | controls]
    sets = [training, dev, checks + fresh]
    for i, left in enumerate(sets):
        for right in sets[i + 1 :]:
            if (
                {r["id"] for _, r in left} & {r["id"] for _, r in right}
                or {vectors.chip(k, r) for k, r in left} & {vectors.chip(k, r) for k, r in right}
                or {r["spatialGroup"] for k, r in left if k.startswith("ch-")}
                & {r["spatialGroup"] for k, r in right if k.startswith("ch-")}
            ):
                raise ValueError("Roof identity, photo or survey cell shared across splits")
    return dict(fit=training, dev=dev, check=checks, fresh=fresh)


def enrollment():
    rows = roster()
    value = {
        key: [
            dict(
                id=r["id"],
                role=k,
                chip=vectors.chip(k, r),
                cell=r.get("spatialGroup", r.get("cell")),
            )
            for k, r in group
        ]
        for key, group in rows.items()
    }
    path = OUT / "enrollment.json"
    if path.exists() and json.loads(path.read_bytes()) != value:
        raise ValueError("Enrolled roofs changed")
    if not path.exists():
        corpus.save(path, value)
    return rows


@lru_cache(maxsize=1)
def previous_drawings():
    return {
        r["id"]: r
        for r in corpus.records(sources.bound(PARENT, "overlap-drawings.jsonl"))
        if r["arm"] == "overlap-stops"
    }


def preceding(im, roof, g, d):
    card = junction.policy_card()
    pairs, prob = junction.evidence(im, roof, g, d["vicmap"], d["proposals"])
    _, edits = junction.model.apply(d["vicmap"], pairs, prob, g, card["options"][card["primary"]])
    reviewed = junction_gate.assess_edits(d["vicmap"], d["proposals"], edits, g)
    policy = junction_gate.checked_card()
    lines, _ = junction_gate.draw(d["vicmap"], reviewed, g, policy["options"][policy["selected"]])
    overlap = parent_model.model
    frame = parent_model.station.StopPhoto(im, roof, g)
    options = overlap.proposals(
        frame, lines, parent_model.fit.observed.FIRST(), parent_model.fit.weights()
    )
    config = parent_model.card()
    return overlap.draw(frame, lines, options, *config["options"][config["selected"]])[0]


def input_for(k, r):
    cache = WORK / "inputs" / (r["id"] + ".json")
    if cache.is_file():
        d = json.loads(cache.read_bytes())
        if d["chip"] != vectors.chip(k, r) or d["id"] != r["id"]:
            raise ValueError("Changed image")
        return d
    prior_path = sources.WORK / "inputs" / (r["id"] + ".json")
    if prior_path.exists():
        d = json.loads(prior_path.read_bytes())
        if d["chip"] != vectors.chip(k, r):
            raise ValueError("Previous input in a different image")
    else:
        d = sources.inference_inputs(k, sources.survey_row(r))
    archived = previous_drawings().get(r["id"])
    if archived:
        if archived["chip"] != d["chip"]:
            raise ValueError("Previous graph in different photograph")
        base = archived["lines"]
    else:
        im, roof, g = field.photo_roof(k, r)
        base = preceding(im, roof, g, d)
    out = dict(
        id=r["id"],
        chip=d["chip"],
        g=d["g"],
        swiss=d["swiss"],
        vicmap=d["vicmap"],
        previous=base,
        proposals=d["proposals"],
    )
    cache.parent.mkdir(exist_ok=True, parents=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, sort_keys=True, allow_nan=False))
    tmp.replace(cache)
    return out


def materialize(job):
    cv2.setNumThreads(1)
    k, r = job
    return input_for(k, r)["id"]


def prepare(which):
    sets = enrollment()
    rows = [(k, sources.survey_row(r)) for group in which for k, r in sets[group]]
    missing = [
        (k, r)
        for k, r in rows
        if not (sources.WORK / "inputs" / (r["id"] + ".json")).is_file()
        and not (WORK / "inputs" / (r["id"] + ".json")).is_file()
    ]
    vectors.make_maps(missing)
    with ProcessPoolExecutor(7) as pool:
        for n, _ in enumerate(pool.map(materialize, rows, chunksize=1), 1):
            if n % 50 == 0:
                print("Prepared", n, "of", len(rows), flush=True)
    print("Completed", which, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", nargs="+", choices=("fit", "dev", "check", "fresh"))
    prepare(p.parse_args().sets)

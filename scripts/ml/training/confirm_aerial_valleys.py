"""Check the final drawing against earlier sealed inputs and an additional unopened flight sample."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial

import cv2

from .. import roof_aerial_junctions as model
from ..scene_training import atomic_json
from . import confirm_aerial_valley_roofs as panel
from . import evaluate_aerial_valleys as first
from .prepare_parallel_folds import compressed, saved

OUT = panel.OUT
VERSIONS = ("v28.1", "v29.1")
DRAW = OUT / "drawings.json.gz"
SEAL = OUT / "drawing-seal.json"
RESULTS = OUT / "results.json"
REFERENCES = OUT / "confirmation-references.json.gz"
PER_ROOF = OUT / "per-roof.json.gz"
read, digest = first.read, first.digest


def refined(r):
    path = (
        first.data.WORK
        / "parent"
        / first.data.PARENT[:16]
        / r["region"]
        / (r["id"] + "-" + r["input"][:16] + ".json.gz")
    )
    record = saved(path)
    if record["input"] != r["input"] or record["parent"] != first.data.PARENT:
        raise ValueError("Parent footprint or image differs")

    def restore(tier):
        archived = r["versions"]["v29"][tier]
        return {
            **record["layers"][tier],
            "lines": archived["lines"],
            "aerialValleyEdits": archived["edits"],
        }

    graph = {
        **restore("automatic"),
        "reviewCrests": restore("review"),
        "version": model.parent.VERSION,
        "checkpointSha256": digest(model.parent.REGISTRATION),
    }
    updated = first.data.layers(model.apply(graph, r["g"]))
    drawings = {}
    for tier, layer in updated.items():
        source = record["layers"][tier]
        by_id = {v["id"]: v for v in layer["lines"]}
        if len(by_id) != len(layer["lines"]):
            raise ValueError("Repeated fold ID")
        for v in source["lines"]:
            if v["kind"] == "valley" or v == by_id.get(v["id"]):
                continue
            allowed = (
                tier == "review"
                and v["id"] not in {x["id"] for x in graph["lines"]}
                and not model.locked(v, model.parent.guard.pending(source))
            )
            traceable = v in layer.get("aerialAlternatives", []) or any(
                m["before"] == v
                for change in layer.get("aerialJunctionEdits", [])
                for m in change["ridges"]
            )
            if not (allowed and traceable):
                raise ValueError("Non-valley changed without an optional review alternative")
        drawings[tier] = dict(
            lines=layer["lines"],
            edits=layer["aerialValleyEdits"],
            junctions=layer.get("aerialJunctionEdits", []),
            alternatives=layer.get("aerialAlternatives", []),
        )
    return {**r, "versions": {VERSIONS[0]: r["versions"]["v28.1"], VERSIONS[1]: drawings}}


def new_roof(uid):
    cv2.setNumThreads(1)
    im, roof, g, _, _ = panel.inputs(uid)
    row = panel.roster()[1][uid]
    return refined(
        dict(
            **first.draw(uid, "Christchurch", "confirmation", im, roof, g),
            tile=row["tile"],
            shape=row["stratum"],
        )
    )


def identity():
    return dict(
        parentSeal=digest(first.SEAL),
        model=digest(model.REGISTRATION),
        code=digest(model.__file__),
        roster=digest(panel.MANIFEST),
        footprints=digest(panel.SHAPES),
    )


def seal(workers):
    previous = first.drawings()
    if SEAL.exists():
        if read(SEAL) != {**identity(), "drawings": digest(DRAW)}:
            raise ValueError("The confirmation drawing changed")
        return
    if panel.LATE.exists():
        raise ValueError("Cannot first seal an opened verification flight")
    registration = dict(
        version=model.VERSION, parent=digest(model.parent.REGISTRATION), code=digest(model.__file__)
    )
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != registration:
        raise ValueError("This model version is already frozen")
    atomic_json(model.REGISTRATION, registration)
    fresh = panel.roster()[1]
    archives = {r["id"] for r in previous.values()}
    fitting = read(first.fit.FIT)
    if fresh.keys() & (
        archives | {uid for k in ("trainIds", "validationIds") for _, uid in fitting[k]}
    ):
        raise ValueError("Overlapping confirmation roofs")
    with ProcessPoolExecutor(workers) as pool:
        revised = list(pool.map(refined, previous.values(), chunksize=12))
        final = list(pool.map(new_roof, sorted(fresh)))
    compressed(DRAW, revised + final)
    atomic_json(SEAL, {**identity(), "drawings": digest(DRAW)})
    print(
        "Sealed",
        len(revised),
        "replays including six signed scenes and",
        len(final),
        "fresh roofs",
        flush=True,
    )


@cache
def drawings():
    if read(SEAL) != {**identity(), "drawings": digest(DRAW)}:
        raise ValueError("Unsynchronized confirmation drawing")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


@cache
def confirmation_references():
    ref = saved(REFERENCES)
    if ref["seal"] != digest(SEAL) or ref["flight"] != digest(panel.LATE):
        raise ValueError("Independent flight differs from the frozen source")
    return ref["references"]


def reference(uid):
    return first.survey.verify_fresh(uid, panel)


def survey_score(uid):
    cv2.setNumThreads(1)
    if uid in panel.roster()[1]:
        return first.score_survey(
            drawings()["confirmation", "Christchurch", uid], confirmation_references()[uid], panel
        )
    return first.score_survey(
        drawings()["new", "Christchurch", uid], first.confirmation_references()[uid], first.panel
    )


def score(workers):
    all_rows = drawings()
    fresh = sorted(panel.roster()[1])
    with ProcessPoolExecutor(workers) as pool:
        if not REFERENCES.exists():
            compressed(
                REFERENCES,
                dict(
                    seal=digest(SEAL),
                    flight=digest(panel.LATE),
                    references=dict(pool.map(reference, fresh)),
                ),
            )
        archived = [
            r
            for batch in pool.map(
                partial(first.regional_score, frozen=drawings), sorted(first.fit.old.jobs("test"))
            )
            for r in batch
        ]
        tested = list(pool.map(survey_score, sorted(first.panel.roster()[1]) + fresh))
    local = first.local_scores(drawings)
    rows = local + archived + tested
    if len(rows) != len(all_rows) or not all(
        r["measurements"]["automatic"][VERSIONS[0]]["referenceM"]
        == r["measurements"]["automatic"][VERSIONS[1]]["referenceM"]
        for r in rows
    ):
        raise ValueError("Unpaired evaluation")
    compressed(PER_ROOF, rows)
    initial = [r for r in tested if r["panel"] == "new"]
    confirmation = [r for r in tested if r["panel"] == "confirmation"]
    groups = {
        "Mooroolbark": local,
        "Bern": [r for r in archived if r["region"] == "Bern"],
        "Christchurch": [r for r in archived if r["region"] == "Christchurch"],
        "First Christchurch panel": initial,
        "Earlier 323": archived + initial,
        "Fresh Christchurch": confirmation,
        "All holdouts": archived + tested,
    }
    groups.update({r["scene"] + "/" + r["id"]: [r] for r in local})
    first.write_results(OUT, rows, groups, panel.LATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)

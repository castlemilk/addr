"""Compare the frozen height-assisted model with v19 on reserved stepped roofs."""

import math
from itertools import combinations

import cv2
import numpy as np

from .. import roof_height_ridges as model
from .. import roof_line_continuity as continuity
from ..scene_training import atomic_json
from . import reserve_weak_ridge_roofs as src
from . import weak_ridge_cases as cases
from . import weak_ridge_heights as heights
from .calibrate_roof_axes import fingerprint
from .evaluate_valley_network import layers
from .measure_line_continuity import ref_identity
from .measure_weak_ridges import measured, totals
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import jobs_for

NAMED = {"1941024", "1941983", "1941984"}
TIERS = ("automatic", "review")
LEDGER = src.REPORT / "per-roof.json.gz"
SCORES = src.REPORT / "scores.json"


def ridge_pairs(rows, refs, g):
    ridges = [(r["id"], np.asarray(r["points"]) * g) for r in rows if r["kind"] == "ridge"]
    reference = np.asarray(refs["ridge"]) * g
    pairs = {}
    for (aid, a), (bid, b) in combinations(ridges, 2):
        band = continuity.overlap(a, b, 1)
        if band is None:
            continue
        one = ref_identity(band[0], continuity.unit(a)[0], reference)
        two = ref_identity(band[1], continuity.unit(b)[0], reference)
        pairs[tuple(sorted((aid, bid)))] = (
            "ambiguous" if one is None or two is None else "same" if one == two else "distinct"
        )
    return pairs


def score(c, card, forest, *, verify=None):
    if c.judge.source == c.history.source:
        raise ValueError("The inference and judging surveys must be independent")
    before = model.parent.predict(c.photo, c.roof, c.g)
    if before["checkpointSha256"] != card["parent"]:
        raise ValueError("v19 baseline changed")
    after = model.refine(c.photo, c.roof, c.g, before, c.history, forest, card["policy"])
    if verify is not None:
        after = verify(c.photo, c.roof, c.history, before, after)
    refs = c.references()
    record = measured(c, before, after, refs, {})
    for tier in TIERS:
        if verify is not None:
            record[tier]["retainedHips"] = layers(after)[tier]["retainedHips"]
        old = ridge_pairs(layers(before)[tier]["lines"], refs, c.g)
        new = ridge_pairs(layers(after)[tier]["lines"], refs, c.g)
        record[tier]["newWidePairs"] = [[*ids, kind] for ids, kind in new.items() if ids not in old]
        record[tier]["newSameRidgePairs"] = [
            list(ids) for ids, kind in new.items() if kind == "same" and old.get(ids) != kind
        ]
    return dict(id=c.id, **record)


def check_reservation(card, archived):
    reg, roster = cases.roster()
    if digest(src.MANIFEST) != card["reserved"] or digest(heights.HEIGHTS) != card["surveys"]:
        raise ValueError("A frozen evaluation input changed")
    known = {r["id"] for r in archived if r["region"] == "Christchurch"}
    for _, split, ids, _ in jobs_for(src.WORK, 55):
        if split == "train":
            known.update(map(str, ids))
    if len({r["id"] for r in roster}) != len(roster) or any(r["id"] in known for r in roster):
        raise ValueError("Fresh cohort overlaps historical roofs")
    groups = {}
    for r in roster:
        if groups.setdefault(r["cluster"], r["split"]) != r["split"]:
            raise ValueError("A neighbourhood crosses cohorts")
    for split, count in reg["counts"].items():
        ids = [r["id"] for r in roster if r["split"] == split]
        if len(ids) != count:
            raise ValueError("Changed split")
        if (
            split == "validation"
            and fingerprint([("Christchurch", i) for i in ids]) != card["validation"]["ids"]
        ):
            raise ValueError("Changed calibration roofs")
    return roster


def run():
    cv2.setNumThreads(1)
    src.REPORT.mkdir(parents=True, exist_ok=True)
    card, forest, signature = model.release(
        model.REGISTRATION.read_bytes(), model.parent.REGISTRATION.read_bytes()
    )
    archived = saved(cases.earlier.REPORT / "held-out-roofs.json.gz")
    roster = check_reservation(card, archived)
    spatial = {r["id"]: r["cluster"] for r in roster}
    prior = {r["id"]: r for r in archived if r["id"] in NAMED and r["region"] == "Christchurch"}
    panels = {
        "diagnostic": cases.registered_cases("christchurch-confirmation"),
        "validation": cases.fresh_cases("validation"),
        "test": cases.fresh_cases("test"),
    }
    rows = []
    summary = {}
    for panel, roofs in panels.items():
        batch = []
        for c in roofs:
            result = score(c, card, forest)
            if panel == "diagnostic":
                for t in TIERS:
                    for k in cases.KINDS:
                        for field, value in prior[c.id][t][k]["v19"].items():
                            if not math.isclose(result[t][k]["v19"][field], value, abs_tol=1e-6):
                                raise ValueError(
                                    f"Archived v19 score changed on {c.id} {t} {k} {field}"
                                )
            batch.append(dict(split=panel, neighbourhood=spatial.get(c.id), **result))
        ids = {r["id"] for r in batch}
        expected = (
            NAMED if panel == "diagnostic" else {r["id"] for r in roster if r["split"] == panel}
        )
        if ids != expected or len(ids) != len(batch):
            raise ValueError("Missing or repeated evaluation roofs")
        aggregate = totals(batch)
        if panel == "validation" and aggregate != card["validation"]["results"]:
            raise ValueError("Inference differs from the validation run used to freeze the model")
        for t in TIERS:
            aggregate[t].update(
                newSameRidgePairs=sum(len(r[t]["newSameRidgePairs"]) for r in batch),
                newWidePairs=sum(len(r[t]["newWidePairs"]) for r in batch),
                roofsWithNewFalseRidges=sum(
                    r[t]["ridge"]["v20"]["wrong"] > r[t]["ridge"]["v19"]["wrong"] for r in batch
                ),
            )
        aggregate["withRidgeReference"] = sum(
            r["review"]["ridge"]["v19"]["marked"] > 0 for r in batch
        )
        if panel != "diagnostic":
            aggregate["neighbourhoods"] = len({r["neighbourhood"] for r in batch})
        rows.extend(batch)
        summary[panel] = aggregate
        print(
            panel,
            len(batch),
            [
                (
                    t,
                    aggregate[t]["ridge"]["v20"]["missed"],
                    aggregate[t]["ridge"]["v20"]["wrong"],
                    aggregate[t]["newSameRidgePairs"],
                )
                for t in TIERS
            ],
            flush=True,
        )
    compressed(LEDGER, rows)
    atomic_json(
        SCORES,
        dict(
            model=signature,
            weights=card["weights"],
            parent=card["parent"],
            reservation=card["reserved"],
            surveys=card["surveys"],
            ledger=digest(LEDGER),
            sets=summary,
        ),
    )


if __name__ == "__main__":
    run()

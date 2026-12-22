"""Freeze a repeat height check on validation, then score a second, geographically independent panel once."""

import argparse

import cv2

from .. import roof_verified_ridges as model
from ..scene_training import atomic_json
from . import evaluate_weak_ridges as first
from . import reserve_ridge_confirmation as reservation
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .measure_weak_ridges import totals
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

REPORT = first.src.REPORT
LEDGER = REPORT / "verified-per-roof.json.gz"
SCORES = REPORT / "independent-confirmation.json"


def measure(roofs):
    card, forest, _ = model.v20.release(
        model.v20.REGISTRATION.read_bytes(), model.v20.parent.REGISTRATION.read_bytes()
    )
    return [first.score(c, card, forest, verify=model.verify) for c in roofs]


def aggregate(rows):
    s = totals(rows)
    s["withRidgeReference"] = sum(r["review"]["ridge"]["v19"]["marked"] > 0 for r in rows)
    for t in first.TIERS:
        s[t].update(
            retainedHips=sum(len(r[t]["retainedHips"]) for r in rows),
            newSameRidgePairs=sum(len(r[t]["newSameRidgePairs"]) for r in rows),
            newWidePairs=sum(len(r[t]["newWidePairs"]) for r in rows),
            roofsWithExtraFalseRidge=sum(
                r[t]["ridge"]["v20"]["wrong"] > r[t]["ridge"]["v19"]["wrong"] for r in rows
            ),
        )
    return s


def version_labels(obj):
    if isinstance(obj, dict):
        return {("v20.1" if k == "v20" else k): version_labels(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [version_labels(v) for v in obj]
    return obj


def freeze():
    binding = dict(
        version=model.VERSION,
        parent=digest(model.v20.REGISTRATION),
        code=digest(model.__file__),
        firstTest=digest(first.SCORES),
        confirmation=digest(reservation.MANIFEST),
    )
    if model.REGISTRATION.exists():
        if any(read(model.REGISTRATION)[k] != value for k, value in binding.items()):
            raise ValueError("Release already frozen with different inputs")
        return
    val = aggregate(measure(cases.fresh_cases("validation")))
    for t in first.TIERS:
        ridge = val[t]["ridge"]
        if (
            val[t]["newClosePairs"]
            or val[t]["newWidePairs"]
            or val[t]["newSameRidgePairs"]
            or any(val[t][k]["lost"] for k in cases.KINDS)
            or ridge["gained"] < 1
            or ridge["v20"]["wrong"] > ridge["v19"]["wrong"]
        ):
            raise ValueError("Further height check failed validation")
    atomic_json(model.REGISTRATION, dict(**binding, validation=version_labels(val)))
    print("Frozen before new geography:", digest(model.REGISTRATION), flush=True)


def confirm():
    signature = model.release(model.REGISTRATION.read_bytes(), model.v20.REGISTRATION.read_bytes())
    registration = read(model.REGISTRATION)
    if (
        digest(reservation.MANIFEST) != registration["confirmation"]
        or digest(first.SCORES) != registration["firstTest"]
        or digest(first.LEDGER) != read(first.SCORES)["ledger"]
    ):
        raise ValueError("Confirmation evidence differs from the frozen release")
    reg = read(reservation.MANIFEST)
    leaves = saved(reservation.SHAPES)
    old = {r["id"]: r for r in saved(first.LEDGER)}
    old_ids = {r["id"] for r in cases.roster()[1]} | set(old)
    new_ids = {r["id"] for r in leaves}
    if len(new_ids) != reg["roofs"] or old_ids & new_ids:
        raise ValueError("Further confirmation includes a previously used roof")
    independent = (
        cases.case(row["id"], "confirmation", im, roof, g, row["bounds"])
        for row, (im, roof, g) in reservation.images()
    )
    panels = [
        ("diagnostic", cases.registered_cases("christchurch-confirmation")),
        ("first-test-replay", cases.fresh_cases("test")),
        ("independent", independent),
    ]
    rows = []
    results = {}
    for name, roofs in panels:
        batch = measure(roofs)
        seen = {r["id"] for r in batch}
        expected = (
            new_ids
            if name == "independent"
            else first.NAMED
            if name == "diagnostic"
            else {r["id"] for r in old.values() if r["split"] == "test"}
        )
        if seen != expected or len(batch) != len(expected):
            raise ValueError("Incomplete panel")
        if name != "independent":
            for r in batch:
                for t in first.TIERS:
                    for k in cases.KINDS:
                        if r[t][k]["v19"] != old[r["id"]][t][k]["v19"]:
                            raise ValueError("v19 baseline changed")
        results[name] = aggregate(batch)
        rows.extend(dict(split=name, **r) for r in batch)
        print(
            name,
            len(batch),
            [
                (
                    t,
                    results[name][t]["ridge"]["v20"]["missed"],
                    results[name][t]["ridge"]["v20"]["wrong"],
                    results[name][t]["newWidePairs"],
                )
                for t in first.TIERS
            ],
            flush=True,
        )
    compressed(LEDGER, version_labels(rows))
    atomic_json(
        SCORES,
        dict(
            version=model.VERSION,
            model=signature,
            earlierRelease=registration["parent"],
            reservation=digest(reservation.MANIFEST),
            neighbourhoods=reg["areas"],
            ledger=digest(LEDGER),
            sets=version_labels(results),
        ),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "confirm"])
    {"freeze": freeze, "confirm": confirm}[parser.parse_args().action]()

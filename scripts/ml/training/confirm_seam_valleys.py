"""Confirm the symmetric duplicate check on archived drawings and a further unopened panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial

import cv2

from .. import roof_seam_guard as model
from ..scene_training import atomic_json
from . import confirm_seam_valley_roofs as panel
from . import evaluate_seam_valleys as base
from .prepare_parallel_folds import compressed, saved

OUT, first, cases = panel.OUT, base.first, base.cases
read, digest = first.read, first.digest
VERSIONS = ("v29.1", "v30.1")
DRAW, SEAL, REFERENCES, PER_ROOF = (
    OUT / name
    for name in (
        "drawings.json.gz",
        "drawing-seal.json",
        "confirmation-references.json.gz",
        "per-roof.json.gz",
    )
)


def refine(row):
    previous = row["versions"]["v30"]
    tiers = {}
    for tier, layer in previous.items():
        updated = model.checked(
            dict(lines=layer["lines"], seamValleyEdits=layer["edits"]), row["g"]
        )
        tiers[tier] = dict(
            lines=updated["lines"],
            edits=updated["seamValleyEdits"],
            blocked=updated["seamConflictChecks"],
        )
    return {**row, "versions": {"v29.1": row["versions"]["v29.1"], "v30.1": tiers}}


def new_roof(uid):
    cv2.setNumThreads(1)
    im, roof, g, _, _ = panel.inputs(uid)
    rec = panel.roster()[1][uid]
    r = base.draw(
        ("fresh", "Christchurch", uid), im, roof, g, tile=rec["tile"], shape=rec["stratum"]
    )
    return refine({**r, "panel": "guardConfirmation"})


def identity():
    return dict(
        parentDrawings=digest(base.SEAL),
        parentResults=digest(base.OUT / "results.json"),
        parentReferences=digest(base.REFERENCES),
        model=digest(model.REGISTRATION),
        code=digest(model.__file__),
        roster=digest(panel.MANIFEST),
        footprints=digest(panel.SHAPES),
    )


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    if panel.LATE.exists() or REFERENCES.exists():
        raise ValueError("Freeze the paired drawings before the new flight")
    card = dict(
        version=model.VERSION, parent=digest(model.parent.REGISTRATION), code=digest(model.__file__)
    )
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != card:
        raise ValueError("This duplicate check is already frozen")
    atomic_json(model.REGISTRATION, card)
    old = base.drawings()
    fit = read(base.OUT / "fit.json")
    reserved = panel.roster()[1]
    known = {r["id"] for r in old.values()} | {
        uid for k in ("training", "validation") for _, uid in fit[k]
    }
    if reserved.keys() & known or len(reserved) != 24:
        raise ValueError("Fresh confirmation roof already used or missing")
    with ProcessPoolExecutor(workers) as pool:
        rows = [refine(r) for r in old.values()] + list(pool.map(new_roof, sorted(reserved)))
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": digest(DRAW)})
    print(
        "Sealed",
        len(old),
        "replays and",
        len(reserved),
        "new roofs ahead of the laser flight",
        flush=True,
    )


@cache
def drawings():
    if read(SEAL) != {**identity(), "drawings": digest(DRAW)}:
        raise ValueError("Paired drawings changed")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


def reference(uid):
    return first.survey.verify_fresh(uid, panel)


@cache
def fresh_refs():
    obj = saved(REFERENCES)
    if (
        obj["seal"] != digest(SEAL)
        or obj["flight"] != digest(panel.LATE)
        or obj["earlier"] != digest(base.REFERENCES)
    ):
        raise ValueError("The survey and frozen drawing do not match")
    return obj["refs"]


def score_one(key):
    group, city, uid = key
    r = drawings()[key]
    if group == "guardConfirmation":
        return first.score_survey(r, fresh_refs()[uid], panel)
    if group == "fresh" and city == "Bern":
        ref = base.reference_bundle()["swiss"][r["tile"]][uid]
        if ref["input"] != r["input"]:
            raise ValueError("Changed Swiss roof")
        return first.scored(r, ref["refs"], None)
    if group == "fresh":
        return first.score_survey(r, base.reference_bundle()["references"][uid], base.panel)
    ds = cases.previous.panel if group == "confirmation" else first.panel
    refs = (
        cases.previous.confirmation_references()
        if group == "confirmation"
        else first.confirmation_references()
    )
    return first.score_survey(r, refs[uid], ds)


def score(workers):
    frozen = drawings()
    with ProcessPoolExecutor(workers) as pool:
        if not REFERENCES.exists():
            compressed(
                REFERENCES,
                dict(
                    seal=digest(SEAL),
                    flight=digest(panel.LATE),
                    earlier=digest(base.REFERENCES),
                    refs=dict(pool.map(reference, sorted(panel.roster()[1]))),
                ),
            )
        regional = [
            r
            for rs in pool.map(
                partial(first.regional_score, frozen=drawings), sorted(cases.fit.old.jobs("test"))
            )
            for r in rs
        ]
        other = list(pool.map(score_one, [k for k in frozen if k[0] not in ("regional", "human")]))
    local = first.local_scores(drawings)
    history = regional + [r for r in other if r["panel"] in ("confirmation", "new")]
    original_fresh = [r for r in other if r["panel"] == "fresh"]
    guard = [r for r in other if r["panel"] == "guardConfirmation"]
    rows = local + history + original_fresh + guard
    measured = {(r["panel"], r["region"], r["id"]): r for r in saved(base.PER_ROOF)}
    change = {}
    byset = {}
    for row in rows:
        key = row["panel"], row["region"], row["id"]
        if key not in measured:
            continue
        r = measured[key]
        for tier in cases.TIERS:
            if row["measurements"][tier]["v29.1"] != r["measurements"][tier]["v29.1"]:
                raise ValueError("Changed v29.1 baseline")
            before = base.drawings()[key]["versions"]["v30"][tier]["lines"]
            after = frozen[key]["versions"]["v30.1"][tier]
            if (
                before == after["lines"]
                and row["measurements"][tier]["v30.1"] != r["measurements"][tier]["v30"]
            ):
                raise ValueError("Identical drawing did not reproduce score")
            if before != after["lines"]:
                if not after["blocked"]:
                    raise ValueError("Undocumented drawing change")
                change.setdefault(tier, []).append(
                    dict(
                        panel=key[0],
                        region=key[1],
                        id=key[2],
                        pairs=[(x["id"], x["other"]) for x in after["blocked"]],
                    )
                )
        byset[key] = row
    if len(frozen) != len(rows) or len(guard) != 24 or len(byset) != len(measured):
        raise ValueError("Incomplete confirmation")
    groups = {
        "Mooroolbark": local,
        "Historical 371": history,
        "Fresh Bern": [r for r in original_fresh if r["region"] == "Bern"],
        "Fresh Christchurch": [r for r in original_fresh if r["region"] == "Christchurch"],
        "Fresh held-out": original_fresh,
        "Additional fresh Christchurch": guard,
        "All 312": original_fresh + guard,
    }
    groups.update({r["scene"] + "/" + r["id"]: [r] for r in local})
    compressed(PER_ROOF, rows)
    atomic_json(
        OUT / "guard-check.json",
        dict(seal=digest(SEAL), previousSeal=digest(base.SEAL), changedDrawings=change),
    )
    first.write_results(OUT, rows, groups, panel.LATE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)

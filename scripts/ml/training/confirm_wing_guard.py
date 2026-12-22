"""Confirm the adjacent-crest check against the first trial and a third independent survey sheet."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache

from .. import roof_wing_guard as model
from ..scene_training import atomic_json
from . import confirm_wing_ridges as last
from .prepare_parallel_folds import compressed, saved

trial, roster = last.trial, last.roster
OUT = roster.OUT.parent / model.VERSION
DATA = roster.WORK / "guard-confirmation"
TILES = ("2604-1201", "2605-1201", "2606-1201", "2605-1202")
MANIFEST, SHAPES, DRAW, SEAL = (
    OUT / p for p in ("bern.json", "bern-inputs.json.gz", "drawings.json.gz", "drawing-seal.json")
)
digest = trial.old.digest
BEFORE, AFTER = "v32.1", "v33.2"


def reserve():
    policy = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        prior=model.previous.registered(),
        continuity=digest(model.continuity.__file__),
        decisionEvidence=digest(last.OUT / "results.json"),
    )
    if model.CARD.exists() and trial.old.read(model.CARD) != policy:
        raise ValueError("Registered policy changed")
    if not model.CARD.exists():
        atomic_json(model.CARD, policy)
    roster.reserve_swiss(
        folder=DATA,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet="1167-13",
        per_tile=55,
        seed="separate-crests/confirmation/",
    )


def jobs():
    for panel, tiles in (("new", TILES), ("previous", last.TILES)):
        for tile in tiles:
            for part in range(4):
                yield panel, tile, part


def pair(job):
    panel, tile, part = job
    work, manifest, shapes = (
        (DATA, MANIFEST, SHAPES) if panel == "new" else (last.DATA, last.MANIFEST, last.SHAPES)
    )
    key = model.registered()
    cfg = model.trial.config()
    out = []
    for j, (uid, im, roof, g) in enumerate(
        roster.frames("Bern", tile, folder=work, manifest=manifest, swiss_shapes=shapes)
    ):
        if j % 4 != part:
            continue
        if panel == "new":
            base, h = trial.development.parent(uid, im, roof, g)
            candidate = model.trial.compute(im, roof, g, base, cfg)
            earlier = model.previous.select(base, candidate, model.previous.registered())
        else:
            r = last.draws()[uid]
            base, earlier, h = r[BEFORE], r["v33.1"], r["input"]
            if h != trial.old.data.cases.data.input_hash(im, roof, g):
                raise ValueError("Source changed on replay")
        after = model.compute(im, roof, g, base, earlier, key)
        out.append(
            dict(
                id=uid,
                input=h,
                g=g,
                region="Bern",
                tile=tile,
                panel=panel,
                **{BEFORE: base, "v33.1": earlier, AFTER: after},
            )
        )
    return out


def identity():
    return dict(
        model=model.registered(),
        priorSeal=digest(last.SEAL),
        footprints=digest(SHAPES),
        swiss=digest(MANIFEST),
    )


def seal(workers):
    if SEAL.exists():
        draws()
        return
    with ProcessPoolExecutor(workers, initializer=trial.development.init) as ex:
        rows = [r for b in ex.map(pair, jobs()) for r in b]
    ids = {r["id"] for r in rows if r["panel"] == "new"}
    expected = {r["id"] for block in saved(SHAPES).values() for r in block}
    earlier = {uid for _, city, uid in trial.drawings() if city == "Bern"} | set(last.draws())
    for p in (trial.OUT / "training.json", trial.prior.OUT / "training.json"):
        earlier.update(
            uid
            for group in trial.old.read(p)["roster"].values()
            for city, uid in group
            if city == "Bern"
        )
    if (
        ids & earlier
        or ids != expected
        or len({r["id"] for r in rows}) != len(rows)
        or {r["id"] for r in rows if r["panel"] == "previous"} != set(last.draws())
        or not ids
    ):
        raise ValueError("Confirmation roster overlap or omission")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": digest(DRAW)})
    print("Frozen", len(rows), "including", len(ids), "new roofs", flush=True)


@cache
def draws():
    if trial.old.read(SEAL) != {**identity(), "drawings": digest(DRAW)}:
        raise ValueError("Drawings changed")
    return {r["id"]: r for r in saved(DRAW)}


def score_tile(job):
    panel, tile = job
    work, manifest = (DATA, MANIFEST) if panel == "new" else (last.DATA, last.MANIFEST)
    spec = trial.old.read(manifest)["tiles"][tile]
    drawn = draws()
    rows = []
    for uid, im, roof, g, shift, tri in trial.prior.data.labels.crests.registered_roofs(
        work, tile, spec
    ):
        if uid not in drawn:
            continue
        r = drawn[uid]
        if (
            r["tile"] != tile
            or r["panel"] != panel
            or trial.old.data.cases.data.input_hash(im, roof, g) != r["input"]
        ):
            raise ValueError("Source or identity mismatch")
        truth = trial.prior.data.labels.swiss_lines(tri, g, shift)
        grid = trial.first.reference_grid(im, roof, g, shift, tri)
        raw = trial.measure_row({**r, "v33": r[AFTER]}, roof, truth, True, grid=grid)
        raw[AFTER] = raw.pop("v33")
        raw["v33.1"] = trial.first.measure_folds(truth, r["v33.1"], g, True)
        raw["v33.1"]["faces"] = trial.first.face_score(grid, trial.first.ref_faces(r["v33.1"]), g)
        raw["conflicts"] = sum(
            q["source"] == "checkAdjacentCrestOrValley" for q in r[AFTER]["wingReview"]
        )
        rows.append(raw)
    return rows


def score(workers):
    block = draws()
    with ProcessPoolExecutor(workers, initializer=trial.development.init) as ex:
        rows = [
            r
            for b in ex.map(
                score_tile,
                [
                    (panel, tile)
                    for panel, tiles in (("new", TILES), ("previous", last.TILES))
                    for tile in tiles
                ],
            )
            for r in b
        ]
    if set(block) != {r["id"] for r in rows}:
        raise ValueError("Missing a score")
    stats = {}
    for k in ("new", "previous"):
        part = [r for r in rows if r["panel"] == k]
        before = last.summary(part)
        after = last.summary([{**r, "v33.1": r[AFTER]} for r in part])
        stats[k] = {
            **before,
            AFTER: after["v33.1"],
            "conflictsReviewed": sum(r["conflicts"] for r in part),
        }
    compressed(OUT / "per-roof.json.gz", rows)
    atomic_json(OUT / "results.json", dict(seal=digest(SEAL), panels=stats))
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "panel",
                "roof",
                "version",
                "feature",
                "missed",
                "false_or_extra",
                "marked",
                "covered_m",
                "marked_m",
            )
        )
        for r in rows:
            for v in (BEFORE, "v33.1", AFTER):
                for k, m in r[v].items():
                    w.writerow(
                        (
                            r["panel"],
                            r["id"],
                            v,
                            k,
                            m["missed"],
                            m.get("contradicted", m.get("extra")),
                            m["marked"],
                            m.get("coveredM"),
                            m.get("markedM"),
                        )
                    )
    print("Scored guarded comparisons", len(rows), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("reserve", "seal", "score"))
    arg.add_argument("--workers", type=int, default=8)
    a = arg.parse_args()
    if a.stage == "reserve":
        reserve()
    elif a.stage == "seal":
        seal(a.workers)
    else:
        score(a.workers)

"""Confirm the ridge-only release on an untouched Swiss survey sheet after component selection."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache

from .. import roof_wing_ridges as release
from ..scene_training import atomic_json
from . import evaluate_wing_axes as trial
from . import roof_wing_roster as roster
from .prepare_parallel_folds import compressed, saved
from .report_roof_faces import whole_roof

OUT = roster.OUT.parent / release.VERSION
DATA = roster.WORK / "confirmation"
SHEET = "1167-33"
TILES = ("2604-1195", "2605-1195", "2606-1195", "2605-1194")
MANIFEST = OUT / "bern.json"
SHAPES = OUT / "bern-inputs.json.gz"
SEAL = OUT / "drawing-seal.json"
DRAW = OUT / "drawings.json.gz"
BEFORE = "v32.1"
AFTER = "v33.1"
digest = trial.old.digest


def reserve():
    meta = dict(
        version=release.VERSION,
        code=digest(release.__file__),
        sourceModel=digest(release.trial.CARD),
        decisionEvidence=digest(roster.OUT / "results.json"),
        policy="Retain whole-wing ridge and face additions. Return additional summit points for review. Use v32.1 automatic apexes.",
    )
    if release.CARD.exists() and trial.old.read(release.CARD) != meta:
        raise ValueError("Ridge registration differs from its decision survey")
    if not release.CARD.exists():
        atomic_json(release.CARD, meta)
    release.registered()
    roster.reserve_swiss(
        folder=DATA,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet=SHEET,
        per_tile=50,
        seed="wing-ridges-independent/",
    )


def jobs():
    return [(t, i) for t in TILES for i in range(4)]


def pair(args):
    tile, part = args
    results = []
    ck = release.registered()
    cfg = release.trial.config()
    for i, (uid, im, roof, g) in enumerate(
        roster.frames("Bern", tile, folder=DATA, manifest=MANIFEST, swiss_shapes=SHAPES)
    ):
        if i % 4 != part:
            continue
        base, h = trial.development.parent(uid, im, roof, g)
        experimental = release.trial.compute(im, roof, g, base, cfg)
        after = release.select(base, experimental, ck)
        results.append(
            dict(
                id=uid,
                tile=tile,
                region="Bern",
                panel="release confirmation",
                g=g,
                input=h,
                **{BEFORE: base, AFTER: after},
            )
        )
    return results


def identity():
    return dict(
        model=release.registered(),
        parentSeal=digest(trial.SEAL),
        source=digest(MANIFEST),
        footprints=digest(SHAPES),
    )


def seal(workers):
    if SEAL.exists():
        draws()
        return
    with ProcessPoolExecutor(workers, initializer=trial.development.init) as ex:
        rows = [r for b in ex.map(pair, jobs()) for r in b]
    ids = {r["id"] for r in rows}
    all_roofs = {r["id"] for block in saved(SHAPES).values() for r in block}
    seen = {uid for _, city, uid in trial.drawings() if city == "Bern"}
    for document in (trial.OUT / "training.json", trial.prior.OUT / "training.json"):
        for split in trial.old.read(document)["roster"].values():
            seen.update(uid for city, uid in split if city == "Bern")
    if len(ids) != len(rows) or not ids or seen & ids or ids != all_roofs:
        raise ValueError("Missing or overlapping independent roofs")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": digest(DRAW), "count": len(rows)})
    print("Sealed ridge release", len(rows), flush=True)


@cache
def draws():
    block = saved(DRAW)
    if trial.old.read(SEAL) != {**identity(), "drawings": digest(DRAW), "count": len(block)}:
        raise ValueError("Source or release changed after the drawings were frozen")
    return {r["id"]: r for r in block}


def score_tile(tile):
    rows = draws()
    out = []
    cfg = trial.old.read(MANIFEST)["tiles"][tile]
    for uid, im, roof, g, shift, tri in trial.prior.data.labels.crests.registered_roofs(
        DATA, tile, cfg
    ):
        if uid not in rows:
            continue
        r = rows[uid]
        assert trial.old.data.cases.data.input_hash(im, roof, g) == r["input"]
        graph = {**r, "v33": r[AFTER]}
        m = trial.measure_row(
            graph,
            roof,
            trial.prior.data.labels.swiss_lines(tri, g, shift),
            True,
            grid=trial.first.reference_grid(im, roof, g, shift, tri),
        )
        m[AFTER] = m.pop("v33")
        out.append(m)
    return out


def summary(block):
    stats = {"roofs": len(block)}
    for v in (BEFORE, AFTER):
        stats[v] = {}
        for k in ("ridge", "valley", "hip", "apex", "faces"):
            vals = [r[v][k] for r in block if k in r[v]]
            if vals:
                stats[v][k] = {
                    m: round(sum(a[m] for a in vals), 4)
                    if all(a.get(m) is not None for a in vals)
                    else None
                    for m in vals[0]
                }
        if all(r["region"] == "Bern" for r in block):
            stats[v]["complete"] = sum(whole_roof(r, v) for r in block)
            stats[v]["valleyRoofs"] = sum(bool(r[v]["valley"]["marked"]) for r in block)
            stats[v]["completeWithValleys"] = sum(
                whole_roof(r, v) for r in block if r[v]["valley"]["marked"]
            )
    return stats


def score(workers):
    fresh = draws()
    with ProcessPoolExecutor(workers, initializer=trial.development.init) as ex:
        independent = [r for b in ex.map(score_tile, TILES) for r in b]
    if {r["id"] for r in independent} != set(fresh):
        raise ValueError("Missed a confirmation score")
    earlier = saved(trial.OUT / "per-roof.json.gz")
    frozen = trial.drawings()
    for row in earlier:
        r = frozen[row["panel"], row["region"], row["id"]]
        select = release.select(r[BEFORE], r["v33"], release.registered())
        if (
            select["lines"] != r["v33"]["lines"]
            or select["roofFaces"] != r["v33"]["roofFaces"]
            or select["apexes"] != r[BEFORE]["apexes"]
        ):
            raise ValueError("Component replay changed unrelated geometry")
        row[AFTER] = {**row["v33"]}
        if "apex" in row[BEFORE]:
            row[AFTER]["apex"] = row[BEFORE]["apex"]
    stats = {"independent Bern": summary(independent)}
    for k in {(r["panel"], r["region"]) for r in earlier}:
        stats["replay " + k[0] + " " + k[1]] = summary(
            [r for r in earlier if (r["panel"], r["region"]) == k]
        )
    compressed(OUT / "per-roof.json.gz", independent)
    atomic_json(OUT / "results.json", dict(seal=digest(SEAL), panels=stats))
    with (OUT / "per-roof.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "panel",
                "region",
                "id",
                "version",
                "kind",
                "marked",
                "missed",
                "confirmed_false_or_extra",
                "unconfirmed",
                "covered_m",
                "marked_m",
            )
        )
        for r in [*independent, *earlier]:
            for v in (BEFORE, AFTER):
                for k, m in r[v].items():
                    writer.writerow(
                        (
                            r["panel"],
                            r["region"],
                            r["id"],
                            v,
                            k,
                            m["marked"],
                            m["missed"],
                            m.get("contradicted", m.get("extra")),
                            m.get("unconfirmed"),
                            m.get("coveredM"),
                            m.get("markedM"),
                        )
                    )
    print("Measured independent roofs", len(independent), flush=True)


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

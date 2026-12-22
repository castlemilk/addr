"""Reserve a third untouched survey sheet to confirm the endpoint changes after visual review."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache

from shapely.geometry import Polygon

from .. import valley_endpoint_guard as guard
from ..scene_training import atomic_json
from . import report_valley_endpoint_drawing as visual
from . import run_valley_endpoint_drawing as previous
from .prepare_parallel_folds import compressed, saved

OUT = previous.OUT.parent / "valley-endpoint-junctions-v34.2"
DATA = previous.source.WORK / "east"
MANIFEST = OUT / "east-source.json"
SHAPES = OUT / "east-inputs.json.gz"
TILES = tuple(f"{x}-{y}" for x in (2607, 2608, 2609) for y in (1197, 1198, 1199))
FROZEN = OUT / "east-drawings.json.gz"
SEAL = OUT / "east-seal.json"
BEFORE, FIRST = previous.V
AFTER = "v34.2"
read = previous.old.old.read


def reserve():
    previous.source.source.reserve_swiss(
        folder=DATA,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet="1167-32",
        per_tile=85,
        seed="valley-endpoint-junctions-confirm/",
    )


def frames(tile):
    yield from previous.source.source.frames(
        "Bern", tile, folder=DATA, manifest=MANIFEST, swiss_shapes=SHAPES
    )


def warm(tile):
    n = 0
    for uid, image, roof, g in frames(tile):
        base, key = previous.batch.previous(uid, image, roof, g)
        previous.options(uid, image, roof, g, base, key)
        n += 1
    print(tile, n, flush=True)


def identity():
    return dict(
        parent=previous.identity(),
        guard=guard.registered(),
        source=guard.digest(MANIFEST),
        footprints=guard.digest(SHAPES),
    )


def east_draw(tile):
    cfg, gate = previous.policy.registered()
    rows = []
    for uid, image, roof, g in frames(tile):
        base, key = previous.batch.previous(uid, image, roof, g)
        opts = previous.options(uid, image, roof, g, base, key)
        first, rank = previous.policy.draw(base, roof, g, opts, gate, cfg["rules"])
        check = guard.conflict(image, roof, g, first)
        graphs = {
            v: {k: graph[k] for k in ("lines", "roofFaces", "apexes")}
            for v, graph in ((BEFORE, base), (FIRST, first))
        }
        rows.append(
            dict(
                id=uid,
                panel="east",
                tile=tile,
                g=g,
                input=key,
                candidates=len(opts),
                ranked=rank,
                check=check,
                **graphs,
            )
        )
    return rows


def seal(workers):
    if SEAL.exists():
        east_drawings()
        return
    with ProcessPoolExecutor(workers, initializer=previous.train.dev.init) as pool:
        rows = [r for group in pool.map(east_draw, TILES) for r in group]
    ids = {r["id"] for r in rows}
    known = set(previous.source.roster())
    cal = read(previous.OUT / "calibration.json")
    known.update(
        cal["trainRoofs"]
        + cal["validationRoofs"]
        + read(previous.OUT / "training.json")["trainRoofs"]
    )
    old = previous.old
    known.update(uid for _, city, uid in old.drawings() if city == "Bern")
    known.update(previous.train.previous.draws())
    known.update(previous.train.previous.last.draws())
    for group in read(previous.train.previous.OUT / "polarity-test-ids.json")["tiles"].values():
        known.update(group)
    for p in (old.OUT / "training.json", old.prior.OUT / "training.json"):
        known.update(
            uid for group in read(p)["roster"].values() for city, uid in group if city == "Bern"
        )
    expected = {r["id"] for group in saved(SHAPES).values() for r in group}
    if len(rows) != len(ids) or ids != expected or ids & known:
        raise ValueError("Third survey has overlapping or missing roof identities")
    compressed(FROZEN, rows)
    atomic_json(SEAL, {**identity(), "drawings": guard.digest(FROZEN)})
    print("Sealed", len(rows), "new roofs", flush=True)


@cache
def east_drawings():
    if read(SEAL) != {**identity(), "drawings": guard.digest(FROZEN)}:
        raise ValueError("The third survey's drawings or model have changed")
    return {r["id"]: r for r in saved(FROZEN)}


def grade_east(tile):
    rows = []
    sealed = east_drawings()
    shapes = {r["id"]: r for r in saved(SHAPES)[tile]}
    builder = previous.old.prior.data.labels
    for uid, image, roof, g, shift, tri in builder.crests.registered_roofs(
        DATA, tile, read(MANIFEST)["tiles"][tile]
    ):
        if uid not in shapes:
            continue
        shape = shapes[uid]
        frozen = Polygon(shape["ring"], shape["holes"])
        r = sealed[uid]
        if (
            r["tile"] != tile
            or g != shape["g"]
            or not roof.equals(frozen)
            or roof.hausdorff_distance(frozen) > 1e-9
            or r["input"] != previous.batch.fingerprint(image, frozen, g)
        ):
            raise ValueError("Third survey inputs differ from the sealed drawing")
        labels = builder.swiss_lines(tri, g, shift)
        grid = previous.old.first.reference_grid(image, frozen, g, shift, tri)
        m = previous.metrics(r, frozen, labels, True, grid=grid)
        m[AFTER] = m[BEFORE] if r["check"] else m[FIRST]
        m["check"] = r["check"]
        rows.append(m)
    return rows


def inspect_checks(job, risky):
    checks = {}
    for uid, image, roof, g, _ in previous.batch.inputs(job):
        if uid not in risky:
            continue
        r = risky[uid]
        if previous.batch.fingerprint(image, roof, g) != r["input"]:
            raise ValueError("Source for crease review changed")
        checks[uid] = guard.conflict(image, roof, g, r[FIRST])
    if set(checks) != set(risky):
        raise ValueError("Missing photograph in crease review")
    return checks


def replay(rows):
    by = defaultdict(dict)
    for r in rows:
        if any(q.get("source") == guard.policy.field.VERSION for q in r[FIRST]["lines"]):
            by[r["panel"], r["tile"]][r["id"]] = r
    jn = {}
    for (panel, tile), risky in by.items():
        targets = (
            [(u, r["address"], r["pfi"]) for u, r in risky.items()] if panel == "mapped" else None
        )
        for uid, check in inspect_checks((panel, tile, targets), risky).items():
            if check:
                jn[tile, uid] = check
    return jn


def grade(workers):
    drawn = previous.draws()
    checks = replay(drawn.values())
    rows = saved(previous.OUT / "per-roof.json.gz")
    if len(rows) != len(drawn) or {(r["panel"], r["id"]) for r in rows} != set(drawn):
        raise ValueError("Earlier signed results have missing roofs")
    for r in rows:
        r["check"] = checks.get((r["tile"], r["id"]))
        r[AFTER] = r[BEFORE] if r["check"] else r[FIRST]
    with ProcessPoolExecutor(workers, initializer=previous.train.dev.init) as pool:
        east = [r for group in pool.map(grade_east, TILES) for r in group]
    if len(east) != len(east_drawings()) or {r["id"] for r in east} != set(east_drawings()):
        raise ValueError("Third survey has missing scores")
    rows.extend(east)
    groups = {
        k: [r for r in rows if r["panel"] in membership]
        for k, membership in [
            ("Mooroolbark", ["human"]),
            ("first two survey areas", ["south", "north"]),
            ("third survey area", ["east"]),
            ("all three survey areas", ["south", "north", "east"]),
        ]
    }
    panels = {}
    for k, rs in groups.items():
        panels[k] = {
            v: {
                **previous.summary(rs, v),
                "bothEndsWithinHalfMetre": sum(r[v]["endsWithinHalfMetre"] for r in rs),
            }
            for v in (BEFORE, FIRST, AFTER)
        }
        panels[k]["withheld"] = sum(bool(r["check"]) for r in rs)
        panels[k]["gainedValleys"] = sum(
            len(set(r[AFTER]["matches"]) - set(r[BEFORE]["matches"])) for r in rs
        )
        panels[k]["lostValleys"] = sum(
            len(set(r[BEFORE]["matches"]) - set(r[AFTER]["matches"])) for r in rs
        )
    compressed(OUT / "per-roof.json.gz", rows)
    atomic_json(
        OUT / "comparison.json",
        dict(
            seal=guard.digest(SEAL),
            earlier=guard.digest(previous.SEAL),
            earlierScores=guard.digest(previous.OUT / "per-roof.json.gz"),
            panels=panels,
        ),
    )
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "area",
                "roof",
                "version",
                "marked_valleys",
                "misses",
                "false",
                "unconfirmed",
                "length_covered_m",
                "length_marked_m",
                "correct_faces",
                "reference_faces",
                "both_ends_within_half_metre",
                "double_line_review",
            ]
        )
        for r in rows:
            for v in (BEFORE, FIRST, AFTER):
                z = r[v]
                q = z["valley"]
                w.writerow(
                    [
                        r["panel"],
                        r["id"],
                        v,
                        q["marked"],
                        q["missed"],
                        q["contradicted"],
                        q["unconfirmed"],
                        q["coveredM"],
                        q["markedM"],
                        z["faces"]["matched"],
                        z["faces"]["marked"],
                        z["endsWithinHalfMetre"],
                        bool(r["check"]) and v == AFTER,
                    ]
                )
    print(panels, flush=True)


def mapped():
    anchor = previous.OUT / "mapped-drawings.json.gz"
    if read(previous.OUT / "mapped-seal.json") != {
        **previous.identity(),
        "drawings": guard.digest(anchor),
    }:
        raise ValueError("The earlier suburb-wide comparison changed")
    rows = saved(anchor)
    checks = replay(r for r in rows if r["status"] == "drawn")
    stats = Counter()
    ledger = []
    for r in rows:
        check = checks.get((r["tile"], r["id"]))
        row = dict(
            address=r["address"],
            property_id=r["pfi"],
            scene=r["tile"],
            roof=r["id"],
            source=r["source"],
            comparison=visual.url(r["tile"], r["id"], "valleyjoins"),
            double_line_review=bool(check),
        )
        if r["status"] == "drawn":
            start, end = r[BEFORE], r[BEFORE if check else FIRST]
            a, b = [len(visual.valley_rows(v)) for v in (start, end)]
            f, h = [len(v["roofFaces"]) for v in (start, end)]
            changed = [q["points"] for q in visual.valley_rows(start)] != [
                q["points"] for q in visual.valley_rows(end)
            ]
            row.update(
                changed=changed, before_valleys=a, after_valleys=b, before_faces=f, after_faces=h
            )
            stats.update(
                dict(
                    drawn=1,
                    changed=int(changed),
                    beforeValleys=a,
                    afterValleys=b,
                    beforeFaces=f,
                    afterFaces=h,
                )
            )
        ledger.append(row)
    with (OUT / "mooroolbark-addresses.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in ledger for k in r)))
        w.writeheader()
        w.writerows(sorted(ledger, key=lambda r: r["address"]))
    atomic_json(
        OUT / "mapped-summary.json",
        dict(
            model=guard.registered(),
            previous=guard.digest(anchor),
            addresses=len(ledger),
            review=len(checks),
            **stats,
            checks=[dict(scene=scene, roof=uid, **q) for (scene, uid), q in checks.items()],
        ),
    )
    print(len(ledger), len(checks), dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "warm", "register", "seal", "grade", "mapped"))
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.stage == "reserve":
        reserve()
    elif a.stage == "warm":
        with ProcessPoolExecutor(a.workers, initializer=previous.train.dev.init) as pool:
            list(pool.map(warm, TILES))
    elif a.stage == "register":
        if guard.CARD.exists() and read(guard.CARD) != guard.registration():
            raise ValueError("An immutable valley junction model already has this version")
        atomic_json(guard.CARD, guard.registration())
    elif a.stage == "seal":
        seal(a.workers)
    elif a.stage == "grade":
        grade(a.workers)
    else:
        mapped()

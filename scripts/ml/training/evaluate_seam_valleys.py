"""Seal image-only paired drawings before retrieving the independent verification surveys."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial

import cv2

from .. import roof_seam_valleys as model
from ..scene_training import atomic_json
from . import calibrate_seam_valleys as cal
from .prepare_parallel_folds import compressed, saved

train, cases = cal.train, cal.cases
first, previous, panel = cases.first, cases.previous, cases.panel
read, digest = first.read, first.digest
OUT = panel.OUT
DRAW, SEAL, REFERENCES, PER_ROOF = (
    OUT / f
    for f in (
        "drawings.json.gz",
        "drawing-seal.json",
        "confirmation-references.json.gz",
        "per-roof.json.gz",
    )
)
VERSIONS = ("v29.1", "v30")


def register():
    fitted, calibrated = read(train.FIT), read(cal.CALIBRATION)
    pairfit = read(cal.paired.FIT)
    ident = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        extractor=digest(model.evidence.__file__),
        parent=cases.PARENT,
        weights=digest(train.WEIGHTS),
        pairWeights=digest(cal.paired.WEIGHTS),
        pairExtractor=digest(model.pairs.__file__),
        policy=calibrated["policy"],
    )
    if (
        ident["pairWeights"] != calibrated["pairWeights"]
        or ident["pairWeights"] != pairfit["weights"]
        or ident["pairExtractor"] != pairfit["features"]
        or pairfit["training"] != digest(train.FIT)
        or ident["weights"] != pairfit["primary"]
        or ident["code"] != calibrated["selector"]
        or ident["extractor"] != fitted["extractor"]
        or any(ident["weights"] != x["weights"] for x in (fitted, calibrated))
        or fitted["sourceTag"] != train.input_tag()
    ):
        raise ValueError("Uncalibrated valley model or changed weights")
    old = {(k[1], k[2]) for k in previous.drawings()}
    nz = {("Christchurch", uid) for uid in panel.roster()[1]}
    ch = {("Bern", uid) for uids in read(panel.BERN_ROOFS)["tiles"].values() for uid in uids}
    training, validation = (set(map(tuple, fitted[k])) for k in ("training", "validation"))
    if validation != set(map(tuple, calibrated["validationIds"])):
        raise ValueError("Calibration rows differ from the validation roster")
    parts = (training, validation, old, nz, ch)
    if any(a & b for i, a in enumerate(parts) for b in parts[i + 1 :]):
        raise ValueError("A roof occurs in more than one split")
    areas = [{t[0] for t in fitted[k]} for k in ("trainAreas", "validationAreas")]
    areas += [{t[0] for t in cases.fit.old.jobs("test")}, set(panel.TILES)]
    if any(a & b for i, a in enumerate(areas) for b in areas[i + 1 :]):
        raise ValueError("Overlapping source tiles")
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != ident:
        raise ValueError("Model version is already registered with another drawing")
    for source, target, sha in (
        (train.WEIGHTS, model.WEIGHTS, ident["weights"]),
        (cal.paired.WEIGHTS, model.PAIR_WEIGHTS, ident["pairWeights"]),
    ):
        if target.exists() and digest(target) != sha:
            raise ValueError("Registered weights changed")
        if not target.exists():
            tmp = target.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(source.read_bytes())
            os.replace(tmp, target)
    atomic_json(OUT / "pair-fit.json", pairfit)
    atomic_json(model.REGISTRATION, ident)
    atomic_json(OUT / "fit.json", fitted)
    atomic_json(OUT / "calibration.json", calibrated)


def draw(key, im, roof, g, **meta):
    group, city, uid = key
    before = cases.base(uid, city, im, roof, g)
    graph = dict(
        **before["automatic"],
        reviewCrests=before["review"],
        version=model.parent.VERSION,
        checkpointSha256=cases.PARENT,
    )
    after = cases.data.layers(model.apply(im, roof, g, graph))
    versions = {v: {} for v in VERSIONS}
    for tier in cases.TIERS:
        old, new = before[tier], after[tier]
        locks = model.geometry.guard.pending(old)
        active = {r["id"]: r for r in new["lines"]}
        if len(active) != len(new["lines"]) or any(
            active.get(r["id"]) != r for r in old["lines"] if model.protected(r, locks)
        ):
            raise ValueError("Changed a protected fold or repeated a fold ID")
        versions["v29.1"][tier] = dict(lines=old["lines"])
        versions["v30"][tier] = dict(lines=new["lines"], edits=new["seamValleyEdits"])
    row = dict(
        id=uid,
        panel=group,
        region=city,
        g=g,
        input=cases.data.input_hash(im, roof, g),
        versions=versions,
        **meta,
    )
    if group not in ("fresh",):
        archive = previous.drawings()[key]
        if archive["input"] != row["input"] or any(
            archive["versions"]["v29.1"][t]["lines"] != versions["v29.1"][t]["lines"]
            for t in cases.TIERS
        ):
            raise ValueError("Replayed v29.1 differs from its archived drawing")
        row.update(
            {
                k: v
                for k, v in archive.items()
                if k not in ("versions", "input", "id", "region", "g", "panel")
            }
        )
    return row


def batch(job):
    cv2.setNumThreads(1)
    group, arg = job
    if group == "regional":
        return [draw(k, im, r, g) for k, im, r, g, _, _ in cases.regional(arg)]
    if group == "freshBern":
        return [
            draw(("fresh", "Bern", uid), im, r, g, tile=arg)
            for uid, im, r, g, _ in panel.bern_cases(arg)
        ]
    if group == "freshNZ":
        im, r, g, _, _ = panel.inputs(arg)
        rec = panel.roster()[1][arg]
        return [
            draw(("fresh", "Christchurch", arg), im, r, g, tile=rec["tile"], shape=rec["stratum"])
        ]
    if group == "human":
        return [draw(k, im, r, g) for k, im, r, g, _, _ in cases.local()]
    k, im, r, g, _, _ = cases.old_panel(arg, labels=False)
    return [draw(k, im, r, g)]


def identity():
    return dict(
        previous=digest(previous.SEAL),
        parent=cases.PARENT,
        model=digest(model.REGISTRATION),
        selector=digest(model.__file__),
        extractor=digest(model.evidence.__file__),
        weights=digest(model.WEIGHTS),
        fitted=digest(OUT / "fit.json"),
        pairFit=digest(OUT / "pair-fit.json"),
        pairWeights=digest(model.PAIR_WEIGHTS),
        pairExtractor=digest(model.pairs.__file__),
        calibrated=digest(OUT / "calibration.json"),
        christchurch=digest(panel.MANIFEST),
        nzFootprints=digest(panel.SHAPES),
        bern=digest(panel.BERN),
        bernFootprints=digest(panel.BERN_ROOFS),
        human=digest(cases.human.HUMANS),
    )


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    if panel.LATE.exists() or REFERENCES.exists():
        raise ValueError("Cannot first seal after opening the confirmation surveys")
    register()
    hist = sorted(k for k in previous.drawings() if k[0] in ("new", "confirmation"))
    schedule = (
        [("freshBern", x) for x in panel.TILES]
        + [("regional", j) for j in sorted(cases.fit.old.jobs("test"))]
        + [("human", None)]
    )
    schedule += [("previous", k[-1]) for k in hist] + [
        ("freshNZ", uid) for uid in sorted(panel.roster()[1])
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch_rows in pool.map(batch, schedule) for r in batch_rows]
    keys = {(r["panel"], r["region"], r["id"]) for r in rows}
    expected = (
        set(previous.drawings())
        | {("fresh", "Bern", uid) for rr in read(panel.BERN_ROOFS)["tiles"].values() for uid in rr}
        | {("fresh", "Christchurch", uid) for uid in panel.roster()[1]}
    )
    if keys != expected or len(keys) != len(rows):
        raise ValueError("Missing or duplicate sealed building")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": digest(DRAW)})
    print("Sealed", len(rows), "paired drawings before extracting confirmation heights", flush=True)


@cache
def drawings():
    if read(SEAL) != {**identity(), "drawings": digest(DRAW)}:
        raise ValueError("Changed drawings, weights, or evaluation inputs")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


@cache
def reference_bundle():
    data = saved(REFERENCES)
    if (
        data["seal"] != digest(SEAL)
        or data["flight"] != digest(panel.LATE)
        or data["bern"] != digest(panel.BERN)
    ):
        raise ValueError("Reference belongs to a different survey flight or drawing")
    return data


def score_panel(key):
    cv2.setNumThreads(1)
    group, city, uid = key
    if group == "fresh" and city == "Bern":
        raise ValueError("Score Swiss 3D faces one tile at a time")
    if group == "fresh":
        return first.score_survey(drawings()[key], reference_bundle()["references"][uid], panel)
    ds = previous.panel if group == "confirmation" else first.panel
    ref = (
        previous.confirmation_references()
        if group == "confirmation"
        else first.confirmation_references()
    )[uid]
    return first.score_survey(drawings()[key], ref, ds)


def bern_references(tile):
    cv2.setNumThreads(1)
    batch = {}
    for uid, im, roof, g, refs in panel.bern_cases(tile, labels=True):
        r = drawings()["fresh", "Bern", uid]
        if r["input"] != cases.data.input_hash(im, roof, g):
            raise ValueError("Bern triangulation is not on the sealed image")
        batch[uid] = dict(tile=tile, input=r["input"], refs=refs)
    return tile, batch


def score_bern(tile):
    cv2.setNumThreads(1)
    rows = []
    allowed = read(panel.BERN_ROOFS)["tiles"][tile]
    reference = reference_bundle()["swiss"][tile]
    if set(allowed) != reference.keys():
        raise ValueError("Incomplete Swiss reference footprint set")
    for uid in allowed:
        r = drawings()["fresh", "Bern", uid]
        b = reference[uid]
        if r["tile"] != b["tile"] or r["input"] != b["input"]:
            raise ValueError("Bern survey belongs to another frozen roof")
        rows.append(first.scored(r, b["refs"], None))
    return rows


def confirm_reference(uid):
    return first.survey.verify_fresh(uid, panel)


def score(workers):
    all_rows = drawings()
    if not panel.LATE.is_file():
        raise ValueError("Obtain the confirmation flight after drawings are sealed")
    fresh = sorted(panel.roster()[1])
    with ProcessPoolExecutor(workers) as pool:
        if not REFERENCES.exists():
            compressed(
                REFERENCES,
                dict(
                    seal=digest(SEAL),
                    flight=digest(panel.LATE),
                    bern=digest(panel.BERN),
                    swiss=dict(pool.map(bern_references, panel.TILES)),
                    references=dict(pool.map(confirm_reference, fresh)),
                ),
            )
        swiss = [r for batch_rows in pool.map(score_bern, panel.TILES) for r in batch_rows]
        regional = [
            r
            for batch_rows in pool.map(
                partial(first.regional_score, frozen=drawings), sorted(cases.fit.old.jobs("test"))
            )
            for r in batch_rows
        ]
        surveys = list(
            pool.map(
                score_panel,
                sorted(
                    k
                    for k in all_rows
                    if k[0] in ("confirmation", "new") or (k[0], k[1]) == ("fresh", "Christchurch")
                ),
            )
        )
    local = first.local_scores(drawings)
    replay = regional + [r for r in surveys if r["panel"] != "fresh"]
    new_nz = [r for r in surveys if r["panel"] == "fresh"]
    rows = local + replay + swiss + new_nz
    if len(rows) != len(all_rows) or len({(x["panel"], x["region"], x["id"]) for x in rows}) != len(
        rows
    ):
        raise ValueError("Unpaired roof scores")
    old_measures = {
        (r["panel"], r["region"], r["id"]): r["measurements"] for r in saved(previous.PER_ROOF)
    }
    for r in local + replay:
        old = old_measures[r["panel"], r["region"], r["id"]]
        if any(old[t]["v29.1"] != r["measurements"][t]["v29.1"] for t in cases.TIERS):
            raise ValueError("v29.1 replay measurements do not reproduce its signed result")
    groups = {
        "Mooroolbark": local,
        "Historical 371": replay,
        "Fresh Bern": swiss,
        "Fresh Christchurch": new_nz,
        "Fresh held-out": swiss + new_nz,
    }
    groups.update({r["scene"] + "/" + r["id"]: [r] for r in local})
    compressed(PER_ROOF, rows)
    first.write_results(OUT, rows, groups, panel.LATE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)

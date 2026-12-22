"""Measure the second face release against v31 and completely separate survey blocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_face_release as model
from ..scene_training import atomic_json
from . import evaluate_roof_faces as first
from . import roof_face_confirmation as panel
from .prepare_parallel_folds import compressed, saved

old, data = first.old, first.data
OUT = panel.OUT
DRAW, SEAL, REFS = (
    OUT / f for f in ("drawings.json.gz", "drawing-seal.json", "verification.json.gz")
)


def jobs():
    yield from data.jobs()
    yield from (("confirmation", "Bern", t) for t in panel.TILES)
    yield from (("confirmation", "Christchurch", key) for key in sorted(panel.roster()[1]))


def frames(job):
    tag, city, key = job
    if tag != "confirmation":
        yield from data.images(job)
    elif city == "Bern":
        for uid, im, roof, g, *_ in data.swiss(panel, key):
            yield uid, im, roof, g
    else:
        im, roof, g, *_ = panel.inputs(key)
        yield key, im, roof, g


def pair(job):
    tag, city, key = job
    config = model.config()
    rows = []
    for uid, im, roof, g in frames(job):
        h = old.data.cases.data.input_hash(im, roof, g)
        if tag == "confirmation":
            base = data.parent("fresh", city, uid, im, roof, g)
            rule, w = first.versions()
            raw = first.model.compute(im, roof, g, base, rule, w)
        else:
            prev = first.drawings()[tag, city, uid]
            if h != prev["input"]:
                raise ValueError("Earlier model used a different photograph")
            base = prev["v31"]
            raw = prev["v32"]
        final = model.compute(im, roof, g, base, raw, config)
        # Every original line and summit must survive with identical type and endpoints.
        present = {(r["kind"], tuple(map(tuple, r["points"]))) for r in final["lines"]}
        if any((r["kind"], tuple(map(tuple, r["points"]))) not in present for r in base["lines"]):
            raise ValueError("Lost an earlier fold")
        if not {tuple(r["point"]) for r in base["apexes"]} <= {
            tuple(r["point"]) for r in final["apexes"]
        }:
            raise ValueError("Lost an earlier apex")
        rows.append(
            dict(
                id=uid,
                panel=tag,
                region=city,
                tile=key,
                g=g,
                input=h,
                v31={k: base[k] for k in ("lines", "apexes")},
                v32_1=final,
            )
        )
    return rows


def identity():
    return dict(
        model=old.digest(model.CARD),
        training=old.digest(OUT / "training.json"),
        previous=old.digest(first.SEAL),
        nz=old.digest(panel.MANIFEST),
        swissIds=old.digest(panel.SWISS_IDS),
        footprints=old.digest(panel.SHAPES),
        survey=old.digest(panel.BERN),
    )


def seal(workers):
    if SEAL.exists():
        draws()
        return
    if panel.LATE.exists() or REFS.exists():
        raise ValueError("Later measurements already opened for this release")
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for block in ex.map(pair, jobs()) for r in block]
    ids = {(r["region"], r["id"]) for r in rows}
    roster = old.read(OUT / "training.json")["roster"]
    deep = old.read(first.OUT / "training.json")
    used = {tuple(r) for k in ("train", "validation") for r in roster[k]} | set(
        map(tuple, deep["training"] + deep["validation"])
    )
    confirm = {
        ("Bern", uid) for vals in old.read(panel.SWISS_IDS)["tiles"].values() for uid in vals
    } | {("Christchurch", uid) for uid in panel.roster()[1]}
    if (
        len(ids) != len(rows)
        or used & ids
        or confirm != {(r["region"], r["id"]) for r in rows if r["panel"] == "confirmation"}
    ):
        raise ValueError("Duplicate, omitted or reused roof")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": old.digest(DRAW)})
    print(
        "Sealed",
        len(rows),
        "roof pairs including",
        len(confirm),
        "additional fresh roofs",
        flush=True,
    )


@cache
def draws():
    if old.read(SEAL) != {**identity(), "drawings": old.digest(DRAW)}:
        raise ValueError("Release diagrams or models changed")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


def verify(uid):
    return old.prior.first.survey.verify_fresh(uid, panel)


def measure(job):
    tag, city, key = job
    dataset = {"replay": data.panel.prior, "fresh": data.panel, "confirmation": panel}.get(tag)

    def report(uid, roof, refs, complete, **kw):
        r = draws()[tag, city, uid]
        row = first.row_scores({**r, "v32": r["v32_1"]}, refs, complete, roof, **kw)
        row["v32.1"] = row.pop("v32")
        return row

    rows = []
    if tag == "human":
        for _, scene, obj, marks, checked, _ in old.human.human_cases(Path("data")):
            roof = Polygon(obj["ring"], obj.get("holes") or [])
            uid = obj["id"]
            r = draws()[tag, city, uid]
            matrix = scene["meters_to_pixel"]
            a = [(k, (np.c_[p, [1, 1]] @ matrix).tolist()) for k, p in marks]
            ref = {k: [p for kind, p in a if kind == k] for k in model.trial.KINDS}
            ref["apex"] = old.signed_junctions(scene, marks)
            row = report(uid, roof, ref, checked, hm=[(np.asarray(p) * r["g"], k) for k, p in a])
            for v in ("v31", "v32.1"):
                s = row[v]["apex"]
                s["contradicted"] = None
                s["unconfirmed"] = s["drawn"] - s["matched"]
            row.update(scene=scene["id"], checked=checked)
            rows.append(row)
    elif city == "Bern":
        for uid, im, roof, g, shift, tri in data.swiss(dataset, key):
            rows.append(
                report(
                    uid,
                    roof,
                    data.labels.swiss_lines(tri, g, shift),
                    True,
                    grid=first.reference_grid(im, roof, g, shift, tri),
                )
            )
    else:
        sources = {
            "replay": (old.SEAL, old.REFS),
            "fresh": (first.SEAL, first.REFS),
            "confirmation": (SEAL, REFS),
        }
        seal, verification = sources[tag]
        src = saved(verification)
        if src["flight"] != old.digest(dataset.LATE) or src["seal"] != old.digest(seal):
            raise ValueError("Mismatched verification flight")
        r = draws()[tag, city, key]
        ref = src["rows"][key]
        _, roof, _, valleys, judge = old.prior.first.survey_truth(r, ref, dataset)
        rows.append(
            report(
                key,
                roof,
                {**ref["refs"], "valley": valleys, "apex": None},
                False,
                judge=judge.classify,
            )
        )
    return rows


def score(workers):
    draws()
    with ProcessPoolExecutor(workers) as ex:
        if not REFS.is_file():
            compressed(
                REFS,
                dict(
                    flight=old.digest(panel.LATE),
                    seal=old.digest(SEAL),
                    rows=dict(ex.map(verify, sorted(panel.roster()[1]))),
                ),
            )
        rows = [r for group in ex.map(measure, jobs()) for r in group]
    compressed(OUT / "per-roof.json.gz", rows)
    groups = {}
    for tag, city in sorted({(r["panel"], r["region"]) for r in rows}):
        items = [r for r in rows if (r["panel"], r["region"]) == (tag, city)]
        obj = {"roofs": len(items)}
        for v in ("v31", "v32.1"):
            obj[v] = {}
            for k in (*model.trial.KINDS, "apex", "faces"):
                vals = [r[v][k] for r in items if k in r[v]]
                if vals:
                    obj[v][k] = {
                        m: round(sum(s[m] for s in vals), 4)
                        if all(s.get(m) is not None for s in vals)
                        else None
                        for m in vals[0]
                    }
        groups[tag + " " + city] = obj
    atomic_json(OUT / "results.json", dict(seal=old.digest(SEAL), panels=groups))
    print("Measured", len(rows), "paired roofs", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=8)
    arg = cli.parse_args()
    (seal if arg.stage == "seal" else score)(arg.workers)

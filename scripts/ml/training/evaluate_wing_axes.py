"""Freeze paired drawings from identical aerials before opening independent roof measurements."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon

from .. import roof_wing_release as model
from ..scene_training import atomic_json
from . import collect_wing_axes as development
from . import confirm_roof_faces as prior
from . import roof_wing_roster as reserve
from . import validate_victorian_apexes as peaks
from .prepare_parallel_folds import compressed, saved

old, first = prior.old, prior.first
OUT = reserve.OUT
DRAW, SEAL, REFS = (
    OUT / f for f in ("drawings.json.gz", "drawing-seal.json", "verification.json.gz")
)
VERSIONS = ("v32.1", "v33")


def jobs():
    yield from (job for job in prior.jobs() if job[0] in ("human", "confirmation"))
    yield from (("new", city, key) for city, key in development.fresh_jobs())


def pair(job):
    panel, city, key = job
    rows = []
    cfg = model.config()
    frames = reserve.frames(city, key) if panel == "new" else prior.frames(job)
    for uid, im, roof, g in frames:
        if panel == "new":
            base, fingerprint = development.parent(uid, im, roof, g)
        else:
            oldrow = prior.draws()[panel, city, uid]
            fingerprint = old.data.cases.data.input_hash(im, roof, g)
            if oldrow["input"] != fingerprint:
                raise ValueError("Source aerial changed since the baseline was scored")
            base = oldrow["v32_1"]
        updated = model.compute(im, roof, g, base, cfg)
        if [(o["points"], o["kind"]) for o in updated["lines"][: len(base["lines"])]] != [
            (o["points"], o["kind"]) for o in base["lines"]
        ] or updated["apexes"][: len(base["apexes"])] != base["apexes"]:
            raise ValueError("Lost or altered an earlier crease")
        rows.append(
            dict(
                id=uid,
                panel=panel,
                region=city,
                tile=key,
                g=g,
                input=fingerprint,
                **{VERSIONS[0]: base, VERSIONS[1]: updated},
            )
        )
    return rows


def identity():
    model.config()
    return dict(
        model=old.digest(model.CARD),
        training=old.digest(OUT / "training.json"),
        wholeRidgeTraining=old.digest(OUT / "extension-training.json"),
        previous=old.digest(prior.SEAL),
        nz=old.digest(reserve.MANIFEST),
        footprints=old.digest(reserve.SHAPES),
        swissFootprints=old.digest(reserve.SWISS_SHAPES),
        survey=old.digest(reserve.BERN),
    )


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    if reserve.LATE.exists() or REFS.exists():
        raise ValueError("Verification evidence was opened before sealing the drawings")
    with ProcessPoolExecutor(workers, initializer=development.init) as ex:
        rows = [r for block in ex.map(pair, jobs()) for r in block]
    identities = {(r["region"], r["id"]) for r in rows}
    roster = old.read(OUT / "training.json")["roster"]
    previously = old.read(prior.OUT / "training.json")["roster"]
    deep = old.read(first.OUT / "training.json")
    developed = {tuple(v) for s in ("train", "validation") for v in roster[s] + previously[s]}
    developed.update(map(tuple, deep["training"] + deep["validation"]))
    new = {("Bern", r["id"]) for block in saved(reserve.SWISS_SHAPES).values() for r in block} | {
        ("Christchurch", u) for u in reserve.roster()[1]
    }
    earlier = {(k[1], k[2]) for k in prior.draws()}
    if (
        len(identities) != len(rows)
        or developed & identities
        or new & earlier
        or new != {(r["region"], r["id"]) for r in rows if r["panel"] == "new"}
    ):
        raise ValueError("Repeated, omitted or training building in test data")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": old.digest(DRAW)})
    print("Sealed", len(rows), "pairs including", len(new), "new roofs", flush=True)


@cache
def drawings():
    if old.read(SEAL) != {**identity(), "drawings": old.digest(DRAW)}:
        raise ValueError("Changing a frozen source invalidates this comparison")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


def later(workers):
    drawings()
    return reserve.earlier.source.parent.old.src.last.verification.prepare(
        workers,
        rows=list(reserve.roster()[1].values()),
        register=reserve.LATE,
        reservation=reserve.MANIFEST,
    )


def verify(uid):
    return old.prior.first.survey.verify_fresh(uid, reserve)


def swiss(tile):
    ids = {r["id"] for r in saved(reserve.SWISS_SHAPES)[tile]}
    spec = old.read(reserve.BERN)["tiles"][tile]
    for uid, im, roof, g, shift, tri in prior.data.labels.crests.registered_roofs(
        reserve.FOLDER, tile, spec
    ):
        if uid in ids:
            yield uid, im, roof, g, shift, tri


def compare(k, truth, items, g):
    xy = [p["point" if k == "apex" else "points"] for p in items]
    if k == "apex":
        return peaks.find(truth, xy, g)
    return old.human.line_match_pairs(
        (np.asarray(truth) * g).tolist(), (np.asarray(xy) * g).tolist()
    )


def measure_row(r, roof, refs, complete, *, judge=None, grid=None, human=None):
    g = r["g"]
    row = {k: r[k] for k in ("panel", "region", "id")}
    for v in VERSIONS:
        layer = r[v]
        scores = first.measure_folds(refs, layer, g, complete, judge)
        faces = first.ref_faces(layer)
        if human is not None:
            evidence = first.face_agreement(
                human,
                scale(roof, xfact=g, yfact=g, origin=(0, 0)),
                [scale(p, xfact=g, yfact=g, origin=(0, 0)) for p in faces],
            )
            total = evidence["closed_regions"]
            hit = evidence["matched_at_half_overlap"]
            scores["faces"] = dict(marked=total, matched=hit, missed=total - hit, drawn=len(faces))
            scores["apex"]["contradicted"] = None
            scores["apex"]["unconfirmed"] = scores["apex"]["drawn"] - scores["apex"]["matched"]
        elif grid is not None:
            scores["faces"] = first.face_score(grid, faces, g)
        row[v] = scores
    row["review"] = {}
    if human is not None:
        row["references"] = {}
    for k in model.geometry.KINDS:
        truth = refs.get(k)
        if truth is None:
            continue
        layer = r["v33"]
        candidates = [p for p in layer["wingReview"] if p["kind"] == k]

        def drawn(v, kind=k):
            return (
                r[v]["apexes"]
                if kind == "apex"
                else [p for p in r[v]["lines"] if p["kind"] == kind]
            )

        taken = {i for i, _ in compare(k, truth, drawn("v33"), g)}
        pending = [i for i in range(len(truth)) if i not in taken]
        matches = compare(k, [truth[i] for i in pending], candidates, g)
        row["review"][k] = dict(shown=len(candidates), additionalMatches=len(matches))
        if human is not None:
            before = {i: p for i, p in compare(k, truth, drawn(VERSIONS[0]), g)}
            after = {i: p for i, p in compare(k, truth, drawn("v33"), g)}
            review = {pending[i]: p for i, p in matches}
            report = []
            for i, q in enumerate(truth):
                result = dict(
                    index=i + 1,
                    before=i in before,
                    after=i in after,
                    reviewRank=review[i] + 1 if i in review else None,
                )
                if k != "apex":
                    qm = np.asarray(q) * g
                    result["lengthM"] = round(float(np.linalg.norm(qm[1] - qm[0])), 3)
                    if i in after or i in review:
                        p = (
                            np.asarray(
                                drawn("v33")[after[i]]["points"]
                                if i in after
                                else candidates[review[i]]["points"]
                            )
                            * g
                        )
                        u = (qm[1] - qm[0]) / max(1e-8, result["lengthM"])
                        projection = np.sort((p - qm[0]) @ u)
                        result["coveredM"] = round(
                            float(
                                max(
                                    0, min(result["lengthM"], projection[1]) - max(0, projection[0])
                                )
                            ),
                            3,
                        )
                report.append(result)
            row["references"][k] = report
    return row


def measure(job):
    panel, city, key = job
    frozen = drawings()
    out = []
    if panel == "human":
        for _, scene, obj, marks, checked, _ in old.human.human_cases(Path("data")):
            uid = obj["id"]
            r = frozen[panel, city, uid]
            roof = Polygon(obj["ring"], obj.get("holes") or [])
            picks = [(k, (np.c_[p, [1, 1]] @ scene["meters_to_pixel"]).tolist()) for k, p in marks]
            refs = {k: [q for kind, q in picks if kind == k] for k in model.parent.trial.KINDS}
            refs["apex"] = old.signed_junctions(scene, marks)
            scores = measure_row(
                r, roof, refs, checked, human=[(np.asarray(q) * r["g"], k) for k, q in picks]
            )
            scores.update(scene=scene["id"], checked=checked)
            out.append(scores)
    elif city == "Bern":
        rows = swiss(key) if panel == "new" else prior.data.swiss(prior.panel, key)
        for uid, im, roof, g, shift, tri in rows:
            out.append(
                measure_row(
                    frozen[panel, city, uid],
                    roof,
                    prior.data.labels.swiss_lines(tri, g, shift),
                    True,
                    grid=first.reference_grid(im, roof, g, shift, tri),
                )
            )
    else:
        dataset, ds, refs = (
            (reserve, SEAL, REFS) if panel == "new" else (prior.panel, prior.SEAL, prior.REFS)
        )
        src = saved(refs)
        if src["flight"] != old.digest(dataset.LATE) or src["seal"] != old.digest(ds):
            raise ValueError("Independent laser flight does not match the drawing register")
        r = frozen[panel, city, key]
        ref = src["rows"][key]
        _, roof, _, valleys, judge = old.prior.first.survey_truth(r, ref, dataset)
        out.append(
            measure_row(
                r,
                roof,
                {**ref["refs"], "valley": valleys, "apex": None},
                False,
                judge=judge.classify,
            )
        )
    return out


def score(workers):
    draws = drawings()
    with ProcessPoolExecutor(workers, initializer=development.init) as ex:
        if not REFS.is_file():
            compressed(
                REFS,
                dict(
                    flight=old.digest(reserve.LATE),
                    seal=old.digest(SEAL),
                    rows=dict(ex.map(verify, sorted(reserve.roster()[1]))),
                ),
            )
        rows = [r for block in ex.map(measure, jobs()) for r in block]
    if set(draws) != {(r["panel"], r["region"], r["id"]) for r in rows}:
        raise ValueError("A drawn roof went ungraded")
    compressed(OUT / "per-roof.json.gz", rows)
    panels = {}
    for group, city in sorted({(r["panel"], r["region"]) for r in rows}):
        block = [r for r in rows if (r["panel"], r["region"]) == (group, city)]
        obj = {"roofs": len(block)}
        for v in (*VERSIONS, "review"):
            obj[v] = {}
            for k in ("ridge", "valley", "hip", "apex", "faces"):
                vals = [r[v][k] for r in block if k in r[v]]
                if vals:
                    obj[v][k] = {
                        m: round(sum(a[m] for a in vals), 4)
                        if all(a.get(m) is not None for a in vals)
                        else None
                        for m in vals[0]
                    }
        if city == "Bern":
            from .report_roof_faces import whole_roof

            valley_roofs = [r for r in block if r["v33"]["valley"]["marked"]]
            obj["complete"] = {
                "valleyRoofs": len(valley_roofs),
                **{
                    v: {
                        "all": sum(whole_roof(r, v) for r in block),
                        "withValleys": sum(whole_roof(r, v) for r in valley_roofs),
                    }
                    for v in VERSIONS
                },
            }
        panels[group + " " + city] = obj
    atomic_json(OUT / "results.json", dict(seal=old.digest(SEAL), panels=panels))
    print("Compared", len(rows), "paired drawings", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("seal", "later", "score"))
    arg.add_argument("--workers", type=int, default=7)
    a = arg.parse_args()
    {"seal": seal, "later": later, "score": score}[a.stage](a.workers)

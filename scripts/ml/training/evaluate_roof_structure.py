"""Seal the two automatic drawings before measuring valleys and apexes on untouched roofs."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .. import evaluate_valleys as human
from .. import roof_automatic_structure as model
from ..scene_training import atomic_json
from . import automatic_roof_cases as data
from . import automatic_roof_roster as panel
from . import confirm_seam_valleys as prior
from . import train_roof_structure as train
from .evaluate_roof_crests import point_distances
from .prepare_parallel_folds import compressed, saved

OUT = panel.OUT
DRAW = OUT / "drawings.json.gz"
SEAL = OUT / "drawing-seal.json"
REFS = OUT / "verification.json.gz"
VERSIONS = ("v30.1", "v31")
read, digest = prior.read, prior.digest


@cache
def goals():
    with (prior.OUT / "branch-recheck.csv").open() as stream:
        return {
            (r["panel"], r["region"], r["roof"], int(r["mark"]))
            for r in csv.DictReader(stream)
            if r["panel"] != "human"
            and (
                (
                    r["oldGroup"] == "absent"
                    and r["reviewAfter"] == "True"
                    and r["reviewBefore"] == "False"
                )
                or (r["region"] == "Bern" and r["newCandidates"] == "0")
            )
        }


def draw(key, im, roof, g, **extra):
    group, city, uid = key
    layers = data.parent_graph(uid, city, im, roof, g)
    base = layers["automatic"]
    if group != "fresh":
        old = prior.drawings()[key]
        if base["lines"] != old["versions"]["v30.1"]["automatic"]["lines"]:
            raise ValueError("Historical baseline did not reproduce")
        for k in ("scene", "signed", "address"):
            if k in old:
                extra[k] = old[k]
    graph = dict(
        **base,
        version=model.parent.VERSION,
        checkpointSha256=digest(model.parent.REGISTRATION),
        reviewCrests=layers["review"],
    )
    after = model.apply(im, roof, g, graph)

    def slim(layer):
        return {k: layer[k] for k in ("lines", "apexes")}

    return dict(
        panel=group,
        region=city,
        id=uid,
        g=g,
        input=data.cases.data.input_hash(im, roof, g),
        **extra,
        edits=after["automaticValleyEdits"],
        versions={
            v: dict(automatic=slim(layer), review=slim(layers["review"]))
            for v, layer in zip(VERSIONS, (base, after), strict=True)
        },
    )


def fresh(job):
    cv2.setNumThreads(1)
    return [
        draw(("fresh", city, uid), im, roof, g, **meta)
        for uid, city, im, roof, g, meta in data.fresh(job)
    ]


def historical_rows():
    targets = {key[:3] for key in goals()}
    for job in sorted(data.cases.fit.old.jobs("test")):
        for row in data.cases.regional(job, only_misses=True):
            if row[0] in targets:
                yield row
    for group, _, uid in sorted(targets):
        if group in ("confirmation", "new"):
            yield data.cases.old_panel(uid)


def identity():
    return dict(
        model=digest(model.REGISTRATION),
        parent=digest(model.parent.REGISTRATION),
        training=digest(train.FIT),
        calibration=digest(OUT / "calibration.json"),
        prior=digest(prior.SEAL),
        nz=digest(panel.MANIFEST),
        swissIds=digest(panel.SWISS_IDS),
        footprints=digest(panel.SHAPES),
    )


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    if panel.LATE.exists() or REFS.exists():
        raise ValueError("Confirmation labels opened before freezing drawings")
    roster = read(train.FIT)["roster"]
    splits = [set(map(tuple, roster[k])) for k in ("train", "validation")]
    splits.extend(
        [
            {(k[1], k[2]) for k in prior.drawings()},
            {("Bern", uid) for ids in read(panel.SWISS_IDS)["tiles"].values() for uid in ids},
            {("Christchurch", uid) for uid in panel.roster()[1]},
        ]
    )
    if any(a & b for i, a in enumerate(splits) for b in splits[i + 1 :]):
        raise ValueError("Roof in more than one split")
    with ProcessPoolExecutor(workers) as ex:
        parts = ex.map(fresh, data.jobs())
        local = [draw(k, im, roof, g) for k, im, roof, g, *_ in data.cases.local()]
        known = [draw(k, im, roof, g) for k, im, roof, g, *_ in historical_rows()]
        new = [r for block in parts for r in block]
    if {(r["region"], r["id"]) for r in new} != (splits[-1] | splits[-2]):
        raise ValueError("Missing reserved roof")
    compressed(DRAW, local + known + new)
    atomic_json(SEAL, {**identity(), "drawings": digest(DRAW)})
    print(
        "Sealed",
        len(local),
        "human,",
        len(known),
        "targeted and",
        len(new),
        "fresh roof pairs",
        flush=True,
    )


@cache
def drawings():
    if read(SEAL) != {**identity(), "drawings": digest(DRAW)}:
        raise ValueError("Sealed drawings changed")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


def verification(uid):
    return prior.first.survey.verify_fresh(uid, panel)


def apex_measure(row, refs, complete):
    output = {}
    for version in VERSIONS:
        layer = row["versions"][version]["automatic"]
        g = row["g"]
        p = np.asarray([r["point"] for r in layer["apexes"]], float).reshape(-1, 2)
        d = point_distances(np.asarray(refs) * g, p * g)
        ends = model.ev.tips(layer, "hip").tolist() + model.ev.tips(layer, "ridge").tolist()
        counts = (
            np.linalg.norm(p[:, None] - np.asarray(ends).reshape(-1, 2), axis=2) * g <= 0.25
        ).sum(1)
        output[version] = dict(
            marked=len(refs),
            drawn=len(p),
            matched=len(d),
            missed=len(refs) - len(d),
            false=len(p) - len(d) if complete else None,
            errorsM=d,
            attached=int((counts > 0).sum()),
            connectedToTwo=int((counts >= 2).sum()),
        )
    return output


def signed_junctions(scene, edges):
    # Only a human-drawn ridge AND a non-collinear hip sharing an endpoint provide
    # local evidence of a summit. Human drawings lack point labels and elevations.
    nodes = defaultdict(list)
    for kind, edge in edges:
        if kind not in ("ridge", "hip"):
            continue
        p = np.asarray(edge)
        u, _, length = model.ev.vectors(p)
        if length < 0.35:
            continue
        for j, pt in enumerate(p):
            nodes[tuple(pt)].append((kind, u * (1 - 2 * j)))
    xy = [
        pt
        for pt, ends in nodes.items()
        if any(
            abs(a @ b) < 0.94
            for k, a in ends
            for other, b in ends
            if k == "ridge" and other == "hip"
        )
    ]
    return (
        np.c_[np.asarray(xy).reshape(-1, 2), np.ones(len(xy))] @ scene["meters_to_pixel"]
    ).tolist()


def summarize_apex(rows):
    out = {}
    for v in VERSIONS:
        items = [r["apex"][v] for r in rows if r.get("apex")]
        errors = [d for item in items for d in item["errorsM"]]
        out[v] = {
            k: sum(r[k] for r in items)
            for k in ("marked", "drawn", "matched", "missed", "attached", "connectedToTwo")
        }
        out[v].update(
            false=sum(r["false"] for r in items)
            if all(r["false"] is not None for r in items)
            else None,
            medianM=round(float(np.median(errors)), 3) if errors else None,
            meanM=round(float(np.mean(errors)), 3) if errors else None,
        )
    return out


def targeted(row):
    key, im, roof, g, refs, judge = row
    r = drawings()[key]
    meas = prior.first.scored(r, refs, judge)
    layers = data.parent_graph(key[-1], key[1], im, roof, g)
    gr = model.ev.valley_groups(model.ev.Photo(im, roof, g), layers)
    proposals = [p for gg in gr for p in gg.points]
    proposals.extend(new["points"] for _, _, new in model.review_options(layers))
    metric_proposals = (np.asarray(proposals) * g).tolist()
    by_mark = {
        i: dict(
            panel=key[0],
            region=key[1],
            roof=key[-1],
            mark=i,
            referenceM=float(np.linalg.norm(np.diff(refs[i - 1], axis=0)) * g),
            candidate=bool(
                human.line_match_pairs([(np.asarray(refs[i - 1]) * g).tolist()], metric_proposals)
            ),
        )
        for k in goals()
        if k[:3] == key
        for i in [k[-1]]
    }
    for ver in VERSIONS:
        pts = [
            (np.array(v["points"]) * g).tolist()
            for v in r["versions"][ver]["automatic"]["lines"]
            if v["kind"] == "valley"
        ]
        truth = (np.asarray(refs) * g).tolist()
        pairs = dict(human.line_match_pairs(truth, pts))
        for i, o in by_mark.items():
            o[ver] = dict(
                matched=i - 1 in pairs,
                coveredM=human.coverage([truth[i - 1]], pts)["human"]["matchedM"],
            )
    return meas, list(by_mark.values())


def swiss_score(tile):
    rows = []
    for uid, im, roof, g, ref in panel.swiss_cases(tile, labels=True):
        r = drawings()["fresh", "Bern", uid]
        if r["input"] != data.cases.data.input_hash(im, roof, g):
            raise ValueError("Swiss image changed")
        scored = prior.first.scored(r, ref["valley"], None)
        scored["apex"] = apex_measure(r, ref["apex"], True)
        rows.append(scored)
    return rows


def nz_score(uid):
    source = saved(REFS)
    if source["seal"] != digest(SEAL) or source["flight"] != digest(panel.LATE):
        raise ValueError("Survey/drawing mismatch")
    r = drawings()["fresh", "Christchurch", uid]
    return prior.first.score_survey(r, source["rows"][uid], panel)


def score(workers):
    drawings()
    local = prior.first.local_scores(drawings)
    for out, (_, scene, obj, marks, _, _) in zip(
        local, human.human_cases(Path("data")), strict=True
    ):
        if out["id"] != obj["id"]:
            raise ValueError("Human roof ID differs")
        out["apex"] = apex_measure(
            drawings()["human", "Mooroolbark", out["id"]], signed_junctions(scene, marks), False
        )
    marks = []
    known = []
    for inp in historical_rows():
        meas, rows = targeted(inp)
        marks.extend(rows)
        known.append(meas)
    uids = sorted(panel.roster()[1])
    with ProcessPoolExecutor(workers) as ex:
        if not REFS.is_file():
            compressed(
                REFS,
                dict(
                    seal=digest(SEAL),
                    flight=digest(panel.LATE),
                    rows=dict(ex.map(verification, uids)),
                ),
            )
        ch = [r for block in ex.map(swiss_score, panel.TILES) for r in block]
        nz = list(ex.map(nz_score, uids))
    regions = {
        "Mooroolbark human edits": local,
        "Known Christchurch": [r for r in known if r["region"] == "Christchurch"],
        "Known Bern": [r for r in known if r["region"] == "Bern"],
        "Fresh Bern": ch,
        "Fresh Christchurch": nz,
        "Fresh total": ch + nz,
    }
    compressed(OUT / "per-roof.json.gz", local + known + ch + nz)
    results = {
        k: dict(roofs=len(v), valleys=prior.first.summarize(v)["automatic"])
        for k, v in regions.items()
    }
    results["Fresh Bern"]["apex"] = summarize_apex(ch)
    results["Mooroolbark human edits"]["junctionProxy"] = summarize_apex(local)
    atomic_json(
        OUT / "results.json",
        dict(
            seal=digest(SEAL),
            panels=results,
            targets=sorted(marks, key=lambda x: (x["region"], x["roof"], x["mark"])),
        ),
    )
    print(json_summary(results), flush=True)


def json_summary(results):
    import json

    return json.dumps(results, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)

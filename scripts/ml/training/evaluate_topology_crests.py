"""Seal both roof drawings before opening the newer survey; score all roofs on the same references."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import cv2
import numpy as np

from .. import roof_unseeded_ridges as model
from ..scene_training import atomic_json
from . import check_gable_crest_alignment as archive
from . import evaluate_offset_gable_steps as old
from . import topology_roofs as panel
from . import trace_height_ridges as tracer
from . import train_topology_crests as fitting
from .prepare_parallel_folds import compressed, saved

OUT = panel.OUT
FRESH = OUT / "fresh-baseline.json.gz"
CHANGES = OUT / "drawings.json.gz"
SEAL = OUT / "drawing-seal.json"
REFERENCES = OUT / "references.json.gz"
ROWS = OUT / "per-roof.json.gz"
RESULTS = OUT / "results.json"
TARGET = "2039746"
VERSIONS = ("v26.2", "v27")
FIELDS = (*old.FIELDS, "offsetGableEdits", "gableCrestRefinements", "gableEaveEdits")
digest = panel.digest


@cache
def baselines():
    # Assemble the last frozen result for every confidence tier individually.
    if any(
        digest(file) != old.read(seal)[key]
        for file, seal, key in (
            (archive.EAVES, archive.EAVE_SEAL, "changes"),
            (archive.CHANGES, archive.SEAL, "changes"),
            (old.CHANGES, old.SEAL, "drawings"),
            (old.FRESH, old.SEAL, "fresh"),
            (archive.EAVE_SEAL, archive.SCORES, "seal"),
            (archive.ROWS, archive.SCORES, "perRoof"),
        )
    ):
        raise ValueError("The v26.2 comparison archive changed")
    delta = archive.current_drawings()
    past = {
        uid: {t: delta.get(uid, {}).get(t, old.baseline(uid)[t]) for t in old.tiers}
        for uid in old.archives().keys() | old.fresh_baselines().keys()
    }
    return {**past, **saved(FRESH)}


def inputs_for(uid):
    return panel if uid in panel.roster()[1] else old.inputs_for(uid)


def keep(layer, fields):
    return {k: layer.get(k, []) for k in fields}


def fresh_draw(uid):
    cv2.setNumThreads(1)
    graph = tracer.trace(uid, "v26.2")
    return uid, {
        t: keep(graph if t == "automatic" else graph["reviewCrests"], FIELDS) for t in old.tiers
    }


def draw(uid):
    cv2.setNumThreads(1)
    ds = inputs_for(uid)
    im, roof, g, bounds, native = ds.inputs(uid)
    xyz = old.ev.bench.raw.points(uid, bounds, g, register=ds.EARLY)
    original = baselines()[uid]
    graph = {
        **original["automatic"],
        "reviewCrests": original["review"],
        "version": model.parent.VERSION,
        "checkpointSha256": digest(model.parent.REGISTRATION),
    }
    result = model.apply(im, roof, g, graph, xyz, native)
    delta = {}
    for tier in old.tiers:
        out = result if tier == "automatic" else result["reviewCrests"]
        if out["surfaceCrestEdits"]:
            lookup = {r["id"]: r for r in out["lines"]}
            if len(lookup) != len(out["lines"]):
                raise ValueError(f"Duplicate line ID on {uid}")
            for r in original[tier]["lines"]:
                if (r.get("humanEdited") or r.get("checked")) and r != lookup.get(r["id"]):
                    raise ValueError(f"Changed a checked line on {uid}")
            for edit in out["surfaceCrestEdits"]:
                if "step" not in edit:
                    continue
                for rid, tip in zip(edit["lines"], edit["step"], strict=True):
                    if tip not in lookup[rid]["points"]:
                        raise ValueError(f"Detached gable end on {uid}")
            delta[tier] = keep(out, (*FIELDS, "surfaceCrestEdits"))
    return uid, delta


def seal(workers):
    identity = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        parent=digest(model.parent.REGISTRATION),
        weights=digest(model.WEIGHTS),
    )
    if model.REGISTRATION.exists() and old.read(model.REGISTRATION) != identity:
        raise ValueError("The registered detector changed")
    atomic_json(model.REGISTRATION, identity)
    fresh = panel.roster()[1]
    tuned = fitting.archive.selection()
    if fresh.keys() & (old.archives().keys() | old.fresh_baselines().keys() | tuned.keys()):
        raise ValueError("Evaluation overlaps fitting or the replay")
    if old.read(model.WEIGHTS)["samples"] != digest(fitting.EXAMPLES):
        raise ValueError("Training samples changed")
    with ProcessPoolExecutor(workers) as pool:
        if not FRESH.exists():
            compressed(FRESH, dict(pool.map(fresh_draw, sorted(fresh))))
        frozen = dict(
            model=digest(model.REGISTRATION),
            parent=digest(archive.EAVE_SEAL),
            baseline=digest(FRESH),
            roster=digest(panel.MANIFEST),
            earlier=digest(panel.EARLY),
        )
        if SEAL.exists():
            if old.read(SEAL) != {**frozen, "drawings": digest(CHANGES)}:
                raise ValueError("Frozen drawings changed")
            return
        if panel.LATE.exists():
            raise ValueError(
                "The confirmation survey was opened before the first drawings were sealed"
            )
        changes = {uid: row for uid, row in pool.map(draw, sorted(baselines()), chunksize=2) if row}
    compressed(CHANGES, changes)
    atomic_json(SEAL, {**frozen, "drawings": digest(CHANGES)})
    print(f"Sealed {len(baselines())} drawings, including {len(fresh)} new roofs", flush=True)


def verify_fresh(uid, dataset=panel):
    """Find independent photo edges and later-flight crests without opening either set of drawings."""
    cv2.setNumThreads(1)
    ev = old.ev
    im, roof, g, bounds, native = dataset.inputs(uid)
    cloud = ev.bench.later.points(uid, bounds, g, register=dataset.LATE)
    judge = ev.previous.reference.survey.Judge(cloud, g)
    image = ev.model.parent.Aerial(im, roof, g, native)
    small = ev.model.parent.earlier.fold_retrace.extract(im, roof, g)[0]
    references = ev.previous.reference.survey.references(
        np.concatenate([small, image.lines / g]), judge
    )
    refs = {kind: ev.previous.reference.merge(lines, g) for kind, lines in references.items()}
    pairs = list(combinations(refs["ridge"], 2))
    pairs.extend(old.survey_search.visible_candidates(roof, g, cloud, image))
    joins = []
    for a, b in pairs:
        a, b = np.asarray(a) * g, np.asarray(b) * g
        i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
        a, b = a[[1 - i, i]], b[[j, 1 - j]]
        if not 0.65 < np.linalg.norm(a[1] - b[0]) < 7.5:
            continue
        join = ev.previous.gables.blind_join(a, b, cloud)
        if not join["verified"]:
            continue
        join["edge"] = (np.asarray(join["edge"]) / g).tolist()
        centre = np.mean(join["edge"], axis=0) * g
        if any(
            np.linalg.norm(centre - np.mean(other["edge"], axis=0) * g) < 1.1 for other in joins
        ):
            continue
        join["ridges"] = [(a / g).tolist(), (b / g).tolist()]
        joins.append(join)
        refs["ridge"].extend(join["ridges"])
    refs["ridge"] = ev.previous.reference.merge(refs["ridge"], g)
    return uid, dict(id=uid, g=g, refs=refs, physicalJoins=joins, laterReturns=len(cloud))


@cache
def scoring_inputs():
    if (
        old.read(SEAL)["drawings"] != digest(CHANGES)
        or old.read(SEAL)["model"] != digest(model.REGISTRATION)
        or old.read(SEAL)["baseline"] != digest(FRESH)
        or old.read(panel.LATE)["reservation"] != digest(panel.MANIFEST)
    ):
        raise ValueError("The drawing or confirmation survey changed")
    return (
        saved(CHANGES),
        {**old.scoring_data()[1], **saved(REFERENCES)},
        {r["id"]: r for r in saved(archive.ROWS)},
    )


def measure(uid):
    delta, references, previous = scoring_inputs()
    ev = old.ev
    ref = references[uid]
    ds = inputs_for(uid)
    info = ds.roster()[1][uid]
    g = ref["g"]
    cloud = ev.bench.later.points(
        uid, info["bounds"], g, register=ds.TEST_LATE if ds is ev.data else ds.LATE
    )
    joins = [j for j in ref["physicalJoins"] if j["verified"]]
    judge = ev.previous.surface.Judge(cloud, g, joins)
    refs = {
        **ref["refs"],
        "valley": [q for q in ref["refs"]["valley"] if judge.verify(q)["accepted"]],
    }
    out = dict(
        id=uid,
        group=info["stratum"] if ds is panel else ("diagnostic" if uid == TARGET else "replay"),
        tile=info["tile"],
        joins=len(joins),
        referenceRidges=len(refs["ridge"]),
    )
    for tier in old.tiers:
        before = baselines()[uid][tier]
        after = delta.get(uid, {}).get(tier, before)
        first = ev.measure(before["lines"], refs, judge, joins, g)
        if uid in previous and any(
            abs(first[k] - previous[uid][tier]["v26.2"][k]) > 1e-6 for k in old.METRICS
        ):
            raise ValueError(f"Could not reproduce archived v26.2 on {uid}, {tier}")
        second = ev.measure(after["lines"], refs, judge, joins, g) if after is not before else first
        checked = []
        for r in after["lines"]:
            if r.get("source") != "measuredSurfaceCrest":
                continue
            line = np.array(r["points"]) * g
            matches = ev.bench.scoring.line_match_pairs(
                (np.asarray(refs["ridge"]) * g).tolist(), [line.tolist()]
            )
            label = int(judge.profile.profile(line))
            result = (
                "reference"
                if matches
                else {1: "survey_ridge", 0: "plane", 2: "hip", 3: "valley", -1: "unresolved"}[label]
            )
            checked.append(
                dict(
                    id=r["id"],
                    ends=r["endTypes"],
                    lengthM=float(np.linalg.norm(line[1] - line[0])),
                    outcome=result,
                    profile=label,
                )
            )
        edits = []
        for change in after.get("surfaceCrestEdits", []):
            e = dict(kind=change["kind"], lines=change["lines"])
            if "step" in change:
                edge = np.asarray(change["step"]) * g
                errors = [
                    sorted(
                        (np.linalg.norm(edge - truth, axis=1) for truth in (a, a[::-1])), key=max
                    )[0]
                    for a in (np.asarray(j["edge"]) * g for j in joins)
                ]
                e["stepTipErrorsM"] = min(errors, key=max).tolist() if errors else None
                e["removedValleys"] = [
                    dict(
                        id=v["line"]["id"], laterType=int(judge.classify([v["line"]["points"]])[0])
                    )
                    for v in change["removed"]
                ]
            edits.append(e)
        out[tier] = {
            VERSIONS[0]: {k: first[k] for k in old.METRICS},
            VERSIONS[1]: {k: second[k] for k in old.METRICS},
            "added": checked,
            "edits": edits,
        }
    return out


def aggregate(rows):
    groups = {
        "diagnostic": [r for r in rows if r["group"] == "diagnostic"],
        "other199": [r for r in rows if r["group"] == "replay"],
        "new54": [r for r in rows if r["group"] not in ("diagnostic", "replay")],
        **{s: [r for r in rows if r["group"] == s] for s in ("rectangular", "offset", "reentrant")},
        "all254": rows,
    }
    totals = {}
    for name, subset in groups.items():
        summary = dict(
            roofs=len(subset),
            referenceRidges=sum(r["referenceRidges"] for r in subset),
            verifiedSteps=sum(r["joins"] for r in subset),
        )
        for t in old.tiers:
            a, b = VERSIONS
            checks = [mark for r in subset for mark in r[t]["added"]]
            summary[t] = {
                v: {m: sum(r[t][v][m] for r in subset) for m in old.METRICS} for v in VERSIONS
            }
            summary[t].update(
                changed=sum(bool(r[t]["added"]) for r in subset),
                gainRoofs=sum(r[t][b]["ridgeM"] - r[t][a]["ridgeM"] > 1e-6 for r in subset),
                lossRoofs=sum(r[t][b]["ridgeM"] - r[t][a]["ridgeM"] < -1e-6 for r in subset),
                additions=dict(Counter(p["outcome"] for p in checks)),
                ends=dict(Counter(end for p in checks for end in p["ends"])),
            )
        totals[name] = summary
    return totals


def score(workers):
    if old.read(SEAL)["drawings"] != digest(CHANGES) or old.read(SEAL)["roster"] != digest(
        panel.MANIFEST
    ):
        raise ValueError("Confirmation needs both frozen drawings")
    with ProcessPoolExecutor(workers) as pool:
        refs = dict(pool.map(verify_fresh, sorted(panel.roster()[1])))
    compressed(REFERENCES, refs)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, sorted(baselines()), chunksize=2))
    compressed(ROWS, rows)
    totals = aggregate(rows)
    atomic_json(
        RESULTS,
        dict(
            sets=totals,
            drawings=digest(SEAL),
            later=digest(panel.LATE),
            references=digest(REFERENCES),
            perRoof=digest(ROWS),
            evaluator=digest(__file__),
        ),
    )
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["building", "footprintGroup", "tier", "version", "referenceRidges", *old.METRICS]
        )
        for r in rows:
            for t in old.tiers:
                for v in VERSIONS:
                    writer.writerow(
                        [
                            r["id"],
                            r["group"],
                            t,
                            v,
                            r["referenceRidges"],
                            *(r[t][v][k] for k in old.METRICS),
                        ]
                    )
    for k, group in totals.items():
        print(
            k,
            [
                [
                    round(group["automatic"][v][m], 2)
                    for m in (
                        "false",
                        "missed",
                        "ridgeM",
                        "ridgeFalse",
                        "ridgeMissed",
                        "doubleRidge",
                    )
                ]
                for v in VERSIONS
            ],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["seal", "score"])
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)

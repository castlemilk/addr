"""Freeze the earlier-flight drawings, then score both models against independent survey lines."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import cv2
import numpy as np

from .. import roof_offset_gable_steps as model
from ..scene_training import atomic_json
from . import check_gable_terminal_bearing as parent
from . import evaluate_surveyed_endpoints as ev
from . import offset_gable_roofs as panel
from . import survey_offset_steps as survey_search
from . import trace_height_ridges as tracer
from .prepare_parallel_folds import compressed, saved

FRESH = panel.OUT / "fresh-baseline.json.gz"
CHANGES = panel.OUT / "drawings.json.gz"
SEAL = panel.OUT / "drawing-seal.json"
REFERENCES = panel.OUT / "references.json.gz"
PER_ROOF = panel.OUT / "per-roof.json.gz"
RESULTS = panel.OUT / "results.json"
TARGETS = {"2148513", "2148533", "1973599"}
VERSIONS = ("v25.1", "v26")
FIELDS = (
    "lines",
    "apexes",
    "gableAbutments",
    "endpointCompletionEdits",
    "parallelChecks",
    "disputedPairs",
)
METRICS = (
    "false",
    "missed",
    "referenceValleys",
    "matched",
    "atJoin",
    "unresolved",
    "valleyM",
    "ridgeM",
    "ridgeReferenceM",
    "ridgeDrawnM",
    "ridgeFalse",
    "ridgeMissed",
    "doubleRidge",
)
tiers = ev.previous.TIERS
digest = panel.digest
read = ev.bench.read


@cache
def archives():
    if (
        digest(ev.PRED) != read(ev.SEAL)["drawings"]
        or digest(parent.CHANGED) != read(parent.SEAL)["changedDrawings"]
        or digest(parent.ROWS) != read(parent.SCORES)["perRoof"]
    ):
        raise ValueError("Previous roof drawings changed")
    rows = {r["id"]: r for r in saved(ev.PRED)}
    delta = saved(parent.CHANGED)
    for uid, r in rows.items():
        for t in tiers:
            r[t] = delta.get(uid, {}).get(t, r[t]["v25"])
    return rows


@cache
def fresh_baselines():
    return saved(FRESH)


def inputs_for(uid):
    return (
        panel
        if uid in panel.roster()[1]
        else ev.data
        if archives()[uid]["group"] == "fresh"
        else ev.data.previous
    )


def baseline(uid):
    return fresh_baselines()[uid] if uid in panel.roster()[1] else archives()[uid]


def fresh_draw(uid):
    cv2.setNumThreads(1)
    graph = tracer.trace(uid, "v25.1")
    return uid, {
        t: {k: (graph if t == "automatic" else graph["reviewCrests"]).get(k, []) for k in FIELDS}
        for t in tiers
    }


def draw(uid):
    cv2.setNumThreads(1)
    ds = inputs_for(uid)
    im, roof, g, b, nat = ds.inputs(uid)
    xyz = ev.bench.raw.points(uid, b, g, register=ds.EARLY)
    old = baseline(uid)
    graph = {
        **old["automatic"],
        "reviewCrests": old["review"],
        "version": model.parent.VERSION,
        "checkpointSha256": digest(model.parent.REGISTRATION),
    }
    changed = model.apply(im, roof, g, graph, xyz, nat)
    result = {}
    for tier in tiers:
        layer = changed if tier == "automatic" else changed["reviewCrests"]
        if layer["offsetGableEdits"]:
            result[tier] = {k: layer[k] for k in [*FIELDS, "offsetGableEdits"]}
            for mark in layer["offsetGableEdits"]:
                for key, endpoint in zip(mark["ridges"], mark["edge"], strict=True):
                    row = next(r for r in layer["lines"] if r["id"] == key)
                    if endpoint not in row["points"]:
                        raise ValueError("Detached gable endpoint")
    return uid, result


def seal(workers):
    from . import train_offset_gable_crests as fit

    identity = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        parent=digest(model.parent.REGISTRATION),
        weights=digest(fit.WEIGHTS),
        examples=digest(fit.EXAMPLES),
    )
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != identity:
        raise ValueError("Frozen model changed")
    atomic_json(model.REGISTRATION, identity)
    fresh = panel.roster()[1]
    if fresh.keys() & (archives().keys() | fit.earlier.selection().keys()):
        raise ValueError("New evaluation overlaps training or replay")
    with ProcessPoolExecutor(workers) as pool:
        if not FRESH.exists():
            compressed(FRESH, dict(pool.map(fresh_draw, sorted(fresh))))
        card = dict(
            model=digest(model.REGISTRATION),
            baseline=digest(parent.SEAL),
            previousEndpoints=digest(ev.SEAL),
            fresh=digest(FRESH),
            roster=digest(panel.MANIFEST),
            early=digest(panel.EARLY),
        )
        if SEAL.exists():
            if read(SEAL) != {**card, "drawings": digest(CHANGES)}:
                raise ValueError("Sealed drawings changed")
            return
        changes = {
            uid: r
            for uid, r in pool.map(draw, sorted(archives().keys() | fresh.keys()), chunksize=2)
            if r
        }
    compressed(CHANGES, changes)
    atomic_json(SEAL, {**card, "drawings": digest(CHANGES)})
    print(
        "Sealed",
        len(archives()),
        "replay and",
        len(fresh),
        "new roofs before opening the new survey",
        flush=True,
    )


def verify(uid):
    """Extract optical reference lines blind to both models; classify them using the later flight."""
    cv2.setNumThreads(1)
    im, roof, g, b, nat = panel.inputs(uid)
    xyz = ev.bench.later.points(uid, b, g, register=panel.LATE)
    judge = ev.previous.reference.survey.Judge(xyz, g)
    image = ev.model.parent.Aerial(im, roof, g, nat)
    full = image.lines / g
    small = ev.model.parent.earlier.fold_retrace.extract(im, roof, g)[0]
    refs = {
        k: ev.previous.reference.merge(v, g)
        for k, v in ev.previous.reference.survey.references(
            np.concatenate([small, full]), judge
        ).items()
    }
    pairs = list(combinations(refs["ridge"], 2))
    observations = read(panel.OUT / "photo-observations.json")
    measured = survey_search.visible_candidates(roof, g, xyz, image)
    for pair in observations.get(uid, []):
        a, b = np.asarray(pair) * im.width / 100 - 0.5
        if not any(
            np.max(np.abs(np.array([x, y]) - np.array([a, b]))) * g < 0.03 for x, y in measured
        ):
            raise ValueError(
                "Photographic observation differs from the independent survey candidate"
            )
        pairs.append((a, b))
    joins = []
    for a, b in pairs:
        a, b = np.asarray(a) * g, np.asarray(b) * g
        i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
        a, b = a[[1 - i, i]], b[[j, 1 - j]]
        if not 0.65 < np.linalg.norm(a[1] - b[0]) < 7.5:
            continue
        join = ev.previous.gables.blind_join(a, b, xyz)
        if not join["verified"]:
            continue
        join["edge"] = (np.asarray(join["edge"]) / g).tolist()
        join["ridges"] = [(a / g).tolist(), (b / g).tolist()]
        centre = np.mean(join["edge"], axis=0) * g
        if not any(np.linalg.norm(centre - np.mean(x["edge"], axis=0) * g) < 1.1 for x in joins):
            joins.append(join)
            refs["ridge"].extend(join["ridges"])
    refs["ridge"] = ev.previous.reference.merge(refs["ridge"], g)
    return uid, dict(id=uid, g=g, refs=refs, physicalJoins=joins, laterReturns=len(xyz))


@cache
def scoring_data():
    if read(SEAL)["drawings"] != digest(CHANGES):
        raise ValueError("Unsealed drawings")
    return (
        saved(CHANGES),
        {**ev.sources()[1], **ev.sources()[2], **saved(REFERENCES)},
        {r["id"]: r for r in saved(parent.ROWS)},
    )


def measure(uid, replacements=None):
    diffs, references, original = scoring_data()
    if replacements is not None:
        diffs = replacements
    r = references[uid]
    ds = inputs_for(uid)
    b = ds.roster()[1][uid]["bounds"]
    g = r["g"]
    later = ev.bench.later.points(uid, b, g, register=ds.TEST_LATE if ds is ev.data else ds.LATE)
    joins = [j for j in r["physicalJoins"] if j["verified"]]
    judge = ev.previous.surface.Judge(later, g, joins)
    refs = {**r["refs"], "valley": [q for q in r["refs"]["valley"] if judge.verify(q)["accepted"]]}
    result = dict(
        id=uid, new=uid in panel.roster()[1], joins=len(joins), tile=ds.roster()[1][uid]["tile"]
    )
    before = baseline(uid)
    for tier in tiers:
        a = before[tier]
        b = diffs.get(uid, {}).get(tier, a)
        first = ev.measure(a["lines"], refs, judge, joins, g)
        if uid in original and any(
            abs(first[k] - original[uid][tier]["v25.1"][k]) > 1e-6 for k in METRICS
        ):
            raise ValueError(f"v25.1 measurement changed for {uid}")
        second = ev.measure(b["lines"], refs, judge, joins, g) if b is not a else first
        edits = []
        for change in b.get("offsetGableEdits", []):
            edge = np.asarray(change["edge"]) * g
            ds_to_truth = [
                min(
                    max(np.linalg.norm(edge - (np.asarray(j["edge"]) * g)[::sign], axis=1))
                    for sign in [1, -1]
                )
                for j in joins
            ]
            edits.append(
                dict(
                    added=len(change["added"]),
                    removed=len(change["removed"]),
                    maxTipErrorM=round(float(min(ds_to_truth)), 3) if ds_to_truth else None,
                )
            )
        result[tier] = {
            "v25.1": {k: first[k] for k in METRICS},
            "v26": {k: second[k] for k in METRICS},
            "edits": edits,
        }
    return result


def aggregate(rows, versions):
    groups = {
        "diagnostic": [r for r in rows if r["id"] in TARGETS],
        "other149": [r for r in rows if not r["new"] and r["id"] not in TARGETS],
        "new48": [r for r in rows if r["new"]],
        "all200": rows,
    }
    totals = {}
    for name, group in groups.items():
        totals[name] = dict(roofs=len(group), verifiedSteps=sum(r["joins"] for r in group))
        for t in tiers:
            totals[name][t] = {
                ver: {m: sum(r[t][ver][m] for r in group) for m in METRICS} for ver in versions
            }
    return totals


def write_csv(rows, versions, path):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "group", "confidence", "version", "verifiedSteps", *METRICS])
        for r in rows:
            for t in tiers:
                for v in versions:
                    w.writerow(
                        [
                            r["id"],
                            "new" if r["new"] else "diagnostic" if r["id"] in TARGETS else "replay",
                            t,
                            v,
                            r["joins"],
                            *(r[t][v][m] for m in METRICS),
                        ]
                    )


def score(workers):
    if not SEAL.exists() or read(SEAL)["model"] != digest(model.REGISTRATION):
        raise ValueError("Confirmation requires sealed drawings")
    with ProcessPoolExecutor(workers) as pool:
        fresh = dict(pool.map(verify, sorted(panel.roster()[1])))
    compressed(REFERENCES, fresh)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, sorted(archives().keys() | fresh.keys()), chunksize=2))
    compressed(PER_ROOF, rows)
    totals = aggregate(rows, VERSIONS)
    atomic_json(
        RESULTS,
        dict(
            sets=totals,
            drawings=digest(SEAL),
            perRoof=digest(PER_ROOF),
            references=digest(REFERENCES),
            photoObservations=digest(panel.OUT / "photo-observations.json"),
            laterFlight=digest(panel.LATE),
        ),
    )
    write_csv(rows, VERSIONS, panel.OUT / "per-roof.csv")
    for name, metrics in totals.items():
        print(
            name,
            metrics["verifiedSteps"],
            [
                (
                    v,
                    [
                        round(metrics["automatic"][v][m], 2)
                        for m in ("false", "missed", "ridgeM", "doubleRidge")
                    ],
                )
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

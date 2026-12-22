"""Freeze valley drawings before measuring type, placement and length on independent roofs."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from .. import evaluate_valleys as human
from .. import roof_valley_placement as model
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from . import check_crest_sections as previous
from . import train_valley_placement as fit
from . import valley_placement_roofs as panel
from .prepare_parallel_folds import compressed, saved

initial = previous.initial
old = initial.old
OUT = panel.OUT
DRAW = OUT / "drawings.json.gz"
LOCAL = OUT / "local-drawings.json.gz"
SEAL = OUT / "drawing-seal.json"
REFS = OUT / "references.json.gz"
ROWS = OUT / "per-roof.json.gz"
RESULTS = OUT / "results.json"
HUMAN = OUT / "mooroolbark.json"
FRESH = OUT / "fresh-baseline.json.gz"
TIERS = old.tiers
VERSIONS = ("v27.1", "v28")
digest = initial.digest
FIELDS = (*previous.FIELDS, "valleyPlacementEdits")


def dataset(uid):
    if uid in panel.roster()[1]:
        return panel
    return previous.panel if uid in previous.panel.roster()[1] else initial.inputs_for(uid)


def keep(graph):
    return {
        t: initial.keep(graph if t == "automatic" else graph["reviewCrests"], FIELDS) for t in TIERS
    }


def fetch_parent(uid):
    cv2.setNumThreads(1)
    return uid, keep(initial.tracer.trace(uid, "v27.1"))


@cache
def fresh_base():
    return saved(FRESH)


def baseline(uid):
    return fresh_base()[uid] if uid in panel.roster()[1] else previous.layers(uid)["v27.1"]


def draws(uid):
    cv2.setNumThreads(1)
    ds = dataset(uid)
    im, roof, g, b, native = ds.inputs(uid)
    cloud = old.ev.bench.raw.points(uid, b, g, register=ds.EARLY)
    base = baseline(uid)
    graph = previous.combine(base, model.parent)
    graph = model.parallel.apply(graph, cloud, g)
    out = model.apply(im, roof, g, graph, cloud, native)
    result = {}
    for tier, layer in keep(out).items():
        if not layer["valleyPlacementEdits"]:
            continue
        original = base[tier]["lines"]
        current = {r["id"]: r for r in layer["lines"]}
        if len(current) != len(layer["lines"]):
            raise ValueError(f"Duplicate line ID on {uid}")
        for r in original:
            if (r["kind"] != "valley" or r.get("checked") or r.get("humanEdited")) and current.get(
                r["id"]
            ) != r:
                raise ValueError(f"Changed a protected line on {uid}")
        result[tier] = layer
    return uid, result


def local_draws():
    outputs = {}
    for row in human.read(human.HUMANS)["cases"]:
        directory = Path("data/scenes") / row["scene"]
        scene = human.read(directory / "latest.json")
        if (
            scene["image_sha256"] != row["sourceSha256"]
            or scene["model_signature"] != row["signature"]
        ):
            raise ValueError("Frozen human benchmark image changed")
        obj = next(o for o in scene["objects"] if o["id"] == row["modelObject"])
        photo = scenes.read_source(directory, scene)
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        _, g = scenes.grid(scene)
        graph = model.optical_baseline(photo, roof, g)
        later = model.apply(photo, roof, g, graph, original=photo)
        outputs[obj["id"]] = dict(
            scene=scene["id"],
            source=row["sourceSha256"],
            signed=row["reviewSha256"],
            layers={v: keep(a) for v, a in zip(VERSIONS, (graph, later), strict=True)},
        )
    return outputs


def seal(workers):
    identity = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        parent=digest(model.parent.REGISTRATION),
        weights=digest(model.WEIGHTS),
    )
    if model.REGISTRATION.exists() and old.read(model.REGISTRATION) != identity:
        raise ValueError("Frozen valley detector changed")
    atomic_json(model.REGISTRATION, identity)
    fresh = panel.roster()[1]
    replay = initial.baselines().keys() | previous.panel.roster()[1].keys()
    if (
        fresh.keys() & (replay | fit.fitting.selection().keys())
        or replay & fit.fitting.selection().keys()
    ):
        raise ValueError("Overlapping fitting/test roofs")
    if old.read(previous.SEAL)["fresh"] != digest(previous.DRAWINGS) or old.read(previous.SEAL)[
        "refinements"
    ] != digest(previous.RESCORED):
        raise ValueError("Parent predictions changed")
    with ProcessPoolExecutor(workers) as pool:
        if not FRESH.exists():
            compressed(FRESH, dict(pool.map(fetch_parent, sorted(fresh))))
        identity = dict(
            model=digest(model.REGISTRATION),
            parentDrawings=digest(previous.SEAL),
            parentReview=digest(model.parallel.__file__),
            freshBaseline=digest(FRESH),
            earlier=digest(panel.EARLY),
            roster=digest(panel.MANIFEST),
            humanRoster=digest(human.HUMANS),
        )
        if SEAL.exists():
            if old.read(SEAL) != {**identity, "drawings": digest(DRAW), "local": digest(LOCAL)}:
                raise ValueError("Sealed valley drawings changed")
            return
        if panel.LATE.exists():
            raise ValueError("Cannot first seal against an opened flight")
        delta = {
            uid: r for uid, r in pool.map(draws, sorted(replay | fresh.keys()), chunksize=2) if r
        }
    compressed(DRAW, delta)
    compressed(LOCAL, local_draws())
    atomic_json(SEAL, {**identity, "drawings": digest(DRAW), "local": digest(LOCAL)})
    print(
        "Sealed",
        len(replay),
        "replays,",
        len(fresh),
        "first-time roofs and six original Mooroolbark images",
        flush=True,
    )


@cache
def archives():
    if old.read(SEAL)["drawings"] != digest(DRAW) or old.read(SEAL)["local"] != digest(LOCAL):
        raise ValueError("Valley drawings differ from the pre-survey seal")
    return (
        saved(DRAW),
        {**previous.references(), **saved(REFS)},
        {r["id"]: r for r in saved(previous.ROWS)},
    )


def matches(refs, lines, g):
    valleys = [r for r in lines if r["kind"] == "valley"]
    drawn = [np.asarray(r["points"]) * g for r in valleys]
    pairs = old.ev.bench.scoring.line_match_pairs(
        [p.tolist() for p in refs], [p.tolist() for p in drawn]
    )
    return {i: drawn[j] for i, j in pairs}


def position(p, q):
    u, size = model.unit(p)
    v, _ = model.unit(q)
    if u @ v < 0:
        q = q[::-1]
        v = -v
    t = np.sort((q - p[0]) @ u)
    lo, hi = max(0.0, t[0]), min(size, t[1])
    samples = p[0] + np.linspace(lo, hi, 9)[:, None] * u
    lateral = np.mean(abs((samples - q[0]) @ model.normal(v)))
    return {"lateral": float(lateral), "tips": np.linalg.norm(q - p, axis=1).tolist()}


def paired_error(refs, a, b, roof, g, versions=VERSIONS):
    ma, mb = [matches(refs, x, g) for x in (a, b)]
    pairs = []
    for i in sorted(ma.keys() & mb.keys()):
        boundary = [roof.boundary.distance(Point(t / g)) * g <= 0.75 for t in refs[i]]
        pairs.append(
            dict(
                reference=i,
                eave=boundary,
                changed=not np.array_equal(ma[i], mb[i]),
                **{v: position(refs[i], x[i]) for v, x in zip(versions, (ma, mb), strict=True)},
            )
        )
    return pairs, sorted(mb.keys() - ma.keys()), sorted(ma.keys() - mb.keys())


def reference_fresh(uid):
    return initial.verify_fresh(uid, panel)


def measure(uid):
    cv2.setNumThreads(1)
    delta, refs_by_id, archived = archives()
    ds = dataset(uid)
    ref = refs_by_id[uid]
    g = ref["g"]
    _, roof, _, b, _ = ds.inputs(uid)
    cloud = old.ev.bench.later.points(
        uid, b, g, register=ds.TEST_LATE if ds is old.ev.data else ds.LATE
    )
    joins = [j for j in ref["physicalJoins"] if j["verified"]]
    judge = old.ev.previous.surface.Judge(cloud, g, joins)
    refs = {
        **ref["refs"],
        "valley": [p for p in ref["refs"]["valley"] if judge.verify(p)["accepted"]],
    }
    metres = [np.asarray(r) * g for r in refs["valley"]]
    before = baseline(uid)
    out = dict(
        id=uid,
        group="fresh" if ds is panel else "replay",
        tile=ds.roster()[1][uid]["tile"],
        referenceM=old.ev.bench.coverage(metres, [])["human"]["totalM"],
    )
    for tier in TIERS:
        a = before[tier]
        b = delta.get(uid, {}).get(tier, a)
        scores = []
        for draw in (a, b):
            if draw is b and b is a and scores:
                scores.append(scores[0])
                continue
            s = old.ev.measure(draw["lines"], refs, judge, joins, g)
            scores.append({k: s[k] for k in old.METRICS})
        if uid in archived and any(
            abs(scores[0][k] - archived[uid][tier]["v27.1"][k]) > 1e-6 for k in old.METRICS
        ):
            raise ValueError(f"v27.1 baseline changed for {uid} on {tier}")
        paired, gained, lost = paired_error(metres, a["lines"], b["lines"], roof, g)
        vals = {r["id"]: r["points"] for r in b["lines"] if r["kind"] == "valley"}
        edits = []
        for edit in b.get("valleyPlacementEdits", []):
            item = dict(id=edit["id"], method=edit["method"])
            p = vals.get(edit["id"])
            before_edit = edit["before"]
            for role, points in (
                ("before", before_edit["points"] if before_edit else None),
                ("after", p),
            ):
                if points is None:
                    continue
                candidate = np.asarray(points) * g
                m = old.ev.bench.scoring.line_match_pairs(
                    [x.tolist() for x in metres], [candidate.tolist()]
                )
                label = int(judge.classify([points])[0])
                item[role] = dict(
                    reference=int(m[0][0]) if m else None,
                    survey=label,
                    lengthM=float(np.linalg.norm(candidate[1] - candidate[0])),
                )
            edits.append(item)
        out[tier] = {
            **dict(zip(VERSIONS, scores, strict=True)),
            "paired": paired,
            "gained": gained,
            "lost": lost,
            "edits": edits,
        }
    return out


def distance_summary(pairs, versions=VERSIONS):
    result = dict(n=len(pairs), eaveEnds=sum(sum(p["eave"]) for p in pairs))
    for v in versions:

        def summary(values):
            return (
                dict(mean=float(np.mean(values)), median=float(np.median(values)))
                if values
                else None
            )

        result[v] = dict(
            lateral=summary([p[v]["lateral"] for p in pairs]),
            markedTip=summary([t for p in pairs for t in p[v]["tips"]]),
            eaveTip=summary(
                [
                    tip
                    for p in pairs
                    for end, tip in zip(p["eave"], p[v]["tips"], strict=True)
                    if end
                ]
            ),
        )
    return result


def aggregate(rows):
    result = {}
    for name, group in (
        ("replay290", [r for r in rows if r["group"] == "replay"]),
        ("unseen45", [r for r in rows if r["group"] == "fresh"]),
        ("all335", rows),
    ):
        record = dict(roofs=len(group), referenceM=sum(r["referenceM"] for r in group))
        for t in TIERS:
            s = {v: {k: sum(r[t][v][k] for r in group) for k in old.METRICS} for v in VERSIONS}
            pairs = [p for r in group for p in r[t]["paired"]]
            edits = [e for r in group for e in r[t]["edits"]]
            s.update(
                common=distance_summary(pairs),
                changedCommon=distance_summary([p for p in pairs if p["changed"]]),
                gained=sum(len(r[t]["gained"]) for r in group),
                lost=sum(len(r[t]["lost"]) for r in group),
                changedRoofs=sum(bool(r[t]["edits"]) for r in group),
                edits=dict(Counter(e["method"] for e in edits)),
            )
            record[t] = s
        result[name] = record
    return result


def human_scores():
    draws = saved(LOCAL)
    rows = []
    for record, scene, obj, marks, complete, _photo in human.human_cases(Path("data")):
        case = draws[obj["id"]]
        if case["source"] != scene["image_sha256"] or case["signed"] != record["reviewSha256"]:
            raise ValueError("Signed roof changed")
        frame = np.asarray(scene["pixel_to_meters"])
        row = {"scene": scene["id"], "id": obj["id"], "complete": complete}
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        forward, g = scenes.grid(scene)
        metric = [np.c_[p, [1, 1]] @ forward * g for k, p in marks if k == "valley"]
        for tier in TIERS:
            layers = [case["layers"][v][tier]["lines"] for v in VERSIONS]
            result = {
                v: human.compare(marks, human.valleys(lines, frame), complete)
                for v, lines in zip(VERSIONS, layers, strict=True)
            }
            paired, gained, lost = paired_error(metric, *layers, roof, g)
            row[tier] = {**result, "paired": paired, "gained": gained, "lost": lost}
        rows.append(row)
    totals = {}
    for t in TIERS:
        totals[t] = {v: {k: sum(r[t][v][k] for r in rows) for k in rows[0][t][v]} for v in VERSIONS}
        totals[t]["common"] = distance_summary([p for r in rows for p in r[t]["paired"]])
    atomic_json(HUMAN, dict(sets=totals, rows=rows, drawingSeal=digest(SEAL)))


def score(workers):
    seal(workers)
    if old.read(panel.LATE)["reservation"] != digest(panel.MANIFEST):
        raise ValueError("Confirmation survey belongs to another area")
    with ProcessPoolExecutor(workers) as pool:
        refs = dict(pool.map(reference_fresh, sorted(panel.roster()[1])))
    compressed(REFS, refs)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(measure, sorted(previous.references().keys() | refs.keys()), chunksize=2)
        )
    compressed(ROWS, rows)
    totals = aggregate(rows)
    human_scores()
    atomic_json(
        RESULTS,
        dict(
            sets=totals,
            seal=digest(SEAL),
            laterFlight=digest(panel.LATE),
            perRoof=digest(ROWS),
            references=digest(REFS),
            human=digest(HUMAN),
            evaluator=digest(__file__),
        ),
    )
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["building", "group", "tier", "version", "referenceM", *old.METRICS])
        for r in rows:
            for t in TIERS:
                for v in VERSIONS:
                    out.writerow(
                        [
                            r["id"],
                            r["group"],
                            t,
                            v,
                            r["referenceM"],
                            *(r[t][v][k] for k in old.METRICS),
                        ]
                    )
    for k, r in totals.items():
        print(
            k,
            {
                v: [
                    round(r["automatic"][v][m], 2)
                    for m in ("valleyM", "matched", "missed", "false", "unresolved")
                ]
                for v in VERSIONS
            },
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=7)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)

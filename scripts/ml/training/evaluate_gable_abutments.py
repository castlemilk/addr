"""Replay both frozen models with the gable correction, then score the same independent references."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import roof_gable_abutments as model
from .. import scene_roof_network as scenes
from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import edit_valley_weights as edit
from . import evaluate_fold_junctions as bench
from . import reserve_weight_roofs as source
from . import score_valley_weights as archive
from .prepare_parallel_folds import compressed
from .trace_height_ridges import inputs, trace

OUT = edit.REPORT.parent / "gable-abutments"
CASE = "1957307"
LINE = "direct-valley-1"
VERSIONS = ("v23", "v24", "v23.1", "v24.1")


def drawings(photo, roof, g, *, base=None, xyz=None, original=None):
    earlier = model.earlier
    if base is None:
        first = earlier.parent.parent.predict(photo, roof, g)
        base = earlier.apply(
            photo, roof, g, earlier.parent.apply(photo, roof, g, first), original=photo
        )
    weighted = model.weighted.apply(photo, roof, g, base, xyz)
    return dict(
        zip(
            VERSIONS,
            (
                base,
                weighted,
                model.apply(photo, roof, g, base, xyz, original),
                model.apply(photo, roof, g, weighted, xyz, original),
            ),
            strict=True,
        )
    )


def score_layers(graphs, judge, meta, sealed=None):
    for tier in archive.TIERS:
        rows = {
            v: (graph if tier == "automatic" else graph["reviewCrests"])
            for v, graph in graphs.items()
        }
        results = {}
        for base, corrected, key in (
            ("v23", "v23.1", "baseline"),
            ("v24", "v24.1", "editedWeights"),
        ):
            old, new = rows[base], rows[corrected]
            if sealed and archive.drawing_hash(old["lines"]) != sealed[key][tier]:
                raise ValueError("Archived drawing changed")
            joins = new["gableAbutments"]
            ends = new["gableEndEdits"]
            existing = {r["id"]: r for r in old["lines"]}
            apexes = {a["id"]: a for a in old["apexes"]}
            for join in joins:
                for item in join["removedValleys"]:
                    row = item["line"]
                    if row["kind"] != "valley" or existing.pop(row["id"]) != row:
                        raise ValueError("Incorrect archived valley")
            for end in ends:
                before, after = end["ridgeBefore"], end["ridgeAfter"]
                if (
                    before["kind"] != "ridge"
                    or before["id"] != after["id"]
                    or existing[before["id"]] != before
                ):
                    raise ValueError("Incorrect archived gable ridge")
                existing[after["id"]] = after
                for item in end["removedHips"]:
                    row = item["line"]
                    if row["kind"] != "hip" or existing.pop(row["id"]) != row:
                        raise ValueError("Incorrect archived hip")
                for change in end["apexes"]:
                    a, b = change["before"], change["after"]
                    if a["id"] != b["id"] or apexes[a["id"]] != a:
                        raise ValueError("Incorrect archived apex")
                    apexes[b["id"]] = b
            if list(existing.values()) != new["lines"] or list(apexes.values()) != new["apexes"]:
                raise ValueError("A gable correction changed unrelated geometry")
            results[base] = judge(old["lines"])
            results[corrected] = judge(new["lines"]) if joins or ends else results[base]
            results[corrected + "Joins"] = joins
            results[corrected + "Ends"] = ends
        meta[tier] = results
    return meta


def survey_case(task):
    cv2.setNumThreads(1)
    group, uid = task
    fresh = group == "chc96v24"
    loader, early, late = (
        (source.inputs, source.EARLY, source.LATE) if fresh else (inputs, *bench.sources("unseen"))
    )
    photo, roof, g, bounds, original = loader(uid, original=True)
    xyz = bench.raw.points(uid, bounds, g, register=early)
    graphs = drawings(photo, roof, g, base=trace(uid, "v23"), xyz=xyz, original=original)
    latest = bench.later.points(uid, bounds, g, register=late)
    judge = bench.check.survey.Judge(latest, g)
    refs = bench.check.survey.references(
        model.earlier.fold_retrace.extract(photo, roof, g)[0], judge
    )
    row = score_layers(
        graphs,
        lambda lines: bench.measure(refs, lines, g, judge.classify),
        dict(id=uid, group=group),
        archive.sealed()["test" if fresh else "replay"][uid],
    )
    if uid == CASE:
        old = next(r for r in graphs["v23"]["lines"] if r["id"] == LINE)
        extended = next(r for r in graphs["v24"]["lines"] if r["id"] == LINE)
        join = next(
            j
            for j in graphs["v23.1"]["gableAbutments"]
            if LINE in [r["line"]["id"] for r in j["removedValleys"]]
        )
        other = model.check(graphs["v23"], model.Aerial(photo, roof, g, original), latest)
        checked = next(j for j in other["gableAbutments"] if j["ridges"] == join["ridges"])
        (end,) = graphs["v23.1"]["gableEndEdits"]
        (verified_end,) = other["gableEndEdits"]
        if verified_end["ridgeAfter"] != end["ridgeAfter"] or [
            h["line"] for h in verified_end["removedHips"]
        ] != [h["line"] for h in end["removedHips"]]:
            raise ValueError("The separate flights disagree on the gable end")
        row["feedback"] = dict(
            interpretation="Two abutting gabled roof sections. The disputed diagonal is not a valley.",
            appliesTo="This interface only",
            source="User review, 27 November 2026",
            g=g,
            originalTile=source.roster()[1][uid]["tile"],
            originalClip=list(original.size),
            earlierFlight=join["height"],
            independentFlight=checked["height"],
            crestSpacingM=join["ridgeOffsetM"],
            gableEndIndependentFlight=verified_end,
            independentHipLabels=judge.classify(
                [h["line"]["points"] for h in end["removedHips"]]
            ).tolist(),
            tracedLengthM={
                v: round(
                    sum(
                        np.linalg.norm(np.diff(r["points"], axis=0)) * g
                        for r in graphs[v]["lines"]
                        if r["id"] == LINE
                    ),
                    4,
                )
                for v in VERSIONS
            },
            archivedSurveyLabels=dict(
                zip(
                    ("v23", "v24"),
                    judge.classify([old["points"], extended["points"]]).tolist(),
                    strict=True,
                )
            ),
            originalRidges=[r for r in graphs["v23"]["lines"] if r["id"] in join["ridges"]],
        )
    return row


def photo_tile(job):
    cv2.setNumThreads(1)
    group = "Bern" if job[1].endswith("bern") else "Christchurch"
    rows = []
    for uid, photo, roof, g, refs, classify in edit.cases(job):
        if edit.stable((group, uid)) % 5:
            continue
        graphs = drawings(photo, roof, g)
        reference = classify if classify is not None else lambda lines: np.zeros(len(lines), int)
        rows.append(
            score_layers(
                graphs,
                partial(bench.measure, refs, g=g, classify=reference),
                dict(id=uid, group=group, area=job[0]),
            )
        )
    return rows


def human_panel():
    for record, scene, obj, labels, complete, photo in human_cases(Path("data")):
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        matrix, g = scenes.grid(scene)
        graphs = drawings(photo, roof, g)
        refs = {
            k: [(np.c_[p, [1, 1]] @ matrix).tolist() for kind, p in labels if kind == k]
            for k in bench.cases.KINDS
        }
        ctx = dict(
            human=True,
            roof=obj["ring"],
            holes=obj.get("holes") or [],
            refs=refs,
            g=g,
            complete=complete,
        )
        yield score_layers(
            graphs,
            partial(archive.measure, ctx),
            dict(id=obj["id"], group="Mooroolbark", humanEdit=record["reviewSha256"]),
        )


def totals(rows):
    result = dict(roofs=len(rows))
    for tier in archive.TIERS:
        res = {}
        for v in VERSIONS:
            res[v] = {
                k: {f: round(sum(r[tier][v][k][f] for r in rows), 5) for f in archive.METRICS}
                for k in bench.cases.KINDS
            }
            if v.endswith(".1"):
                joins = [j for r in rows for j in r[tier][v + "Joins"]]
                res[v]["abutments"] = len(joins)
                res[v]["changedRoofs"] = sum(bool(r[tier][v + "Joins"]) for r in rows)
        result[tier] = res
    return result


def run(workers):
    all_rows = []
    survey_jobs = [("chc96v24", uid) for uid in source.roster()[1]]
    survey_jobs += [("chc96v23", r["id"]) for r in bench.study_rows(True) if r["split"] == "unseen"]
    with ProcessPoolExecutor(workers) as pool:
        all_rows.extend(pool.map(survey_case, survey_jobs, chunksize=2))
        for rows in pool.map(photo_tile, sorted(edit.jobs("test"))):
            all_rows.extend(rows)
    all_rows.extend(human_panel())
    expected = dict(chc96v24=96, chc96v23=96, Mooroolbark=6, Bern=149, Christchurch=76)
    if Counter(r["group"] for r in all_rows) != expected or len(
        {(r["group"], r["id"]) for r in all_rows}
    ) != len(all_rows):
        raise ValueError("Incomplete replay")
    main = bench.read(edit.REPORT / "scores.json")["sets"]
    replay = bench.read(edit.REPORT / "photo-replay.json")["groups"]
    original = {
        "chc96v24": main["fresh"],
        "chc96v23": main["replay96"],
        "Mooroolbark": main["signedMooroolbark"],
        **replay,
    }
    sums = {}
    for group in expected:
        sums[group] = totals([r for r in all_rows if r["group"] == group])
        for tier in archive.TIERS:
            for v, k in (("v23", "baseline"), ("v24", "editedWeights")):
                for kind in bench.cases.KINDS:
                    if sums[group][tier][v][kind] != original[group][tier][k][kind]:
                        raise ValueError(
                            f"Previous measurements changed on {group} {tier} {v} {kind}"
                        )
    case = next(r for r in all_rows if r["id"] == CASE and r["group"] == "chc96v24")
    ledger = OUT / "per-roof.json.gz"
    OUT.mkdir(parents=True, exist_ok=True)
    compressed(ledger, all_rows)
    atomic_json(OUT / "case.json", case)
    atomic_json(
        OUT / "results.json",
        dict(
            model=model.weighted.file_hash(model.REGISTRATION),
            previousScores=model.weighted.file_hash(edit.REPORT / "scores.json"),
            ledger=model.weighted.file_hash(ledger),
            sets=sums,
            otherRoofs=len(all_rows) - 1,
            otherChanged={
                v: {
                    t: sum(bool(r[t][v + "Joins"]) for r in all_rows if r is not case)
                    for t in archive.TIERS
                }
                for v in ("v23.1", "v24.1")
            },
        ),
    )
    print(
        f"Checked both drawing layers and both parent models on {len(all_rows)} roofs.", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)

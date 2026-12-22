"""Replay a frozen single-axis release on the exact prior roster and two reserved Bern tiles."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import roof_axis_selection as selection
from .. import roof_pair_axes as model
from .. import scene_roof_network as scenes
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import confirm_fold_safeguard as confirmation
from . import evaluate_fold_consensus as prior_eval
from . import evaluate_fold_endpoints as evidence
from . import reserve_fold_consensus as previous_reserve
from . import reserve_roof_axes as reserve
from .batch_valley_network import link
from .calibrate_roof_axes import control_graph, control_losses, fingerprint, versions
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import WORK as OLD
from .fit_fold_endpoints import iterator, jobs
from .fit_roof_axes import REPORT, WORK
from .fit_valley_network import case_keys
from .measure_line_continuity import CLASSES
from .prepare_direct_valleys import digest
from .prepare_fold_consensus import records
from .prepare_parallel_folds import compressed, saved

STAGES = ("v14", "v15", "v17.1", "v18")
PRIOR = prior_eval.FINAL
KINDS = evidence.KINDS


def checked_versions(photo, roof, g, base, previous, release):
    v = versions(photo, roof, g, base, previous)
    card, forests, signature = release
    v["v18"] = selection.refine(photo, roof, g, v, card, forests, signature)
    for t, old in layers(v["v17.1"]).items():
        after = layers(v["v18"])[t]
        by = {line["id"]: line for line in old["lines"]}
        new = {line["id"]: line for line in after["lines"]}
        moves = {a["kept"]: a for a in after["axisAdjustments"]}
        removed = {i for a in moves.values() for i in a["lines"] if i != a["kept"] and i in by}
        if (
            by.keys() - new.keys() != removed
            or new.keys() - by.keys()
            or len(by) != len(old["lines"])
            or len(new) != len(after["lines"])
            or old["apexes"] != after["apexes"]
        ):
            raise ValueError("Undocumented removal, addition or junction change")
        for i, row in new.items():
            if i not in moves:
                if row != by[i]:
                    raise ValueError("An unrelated fold changed")
                continue
            move = moves[i]
            if (
                row["kind"] not in model.TYPES
                or row["source"] not in model.pair_model.SOURCES
                or move["before"] != by[i]["points"]
                or move["after"] != row["points"]
                or {**by[i], "points": row["points"]} != row
                or sum(k in new for k in move["lines"]) != 1
            ):
                raise ValueError("Single-axis edit cannot be reproduced")
    return v


def decisions(rows, refs, kind, g, clf):
    selected = [a for a in rows if a["kind"] == kind]
    matches = line_match_pairs(
        (np.asarray(refs[kind]) * g).tolist(),
        (np.asarray([line["points"] for line in selected]) * g).tolist(),
    )
    hits = {selected[j]["id"]: i for i, j in matches}
    extra = [a for a in selected if a["id"] not in hits]
    result = {k: "matched" for k in hits}
    if clf is None:
        result.update({a["id"]: "wrong" for a in extra})
    elif extra:
        result.update(
            {
                a["id"]: ("wrong" if value >= 0 and value != CLASSES[kind] else "unconfirmed")
                for a, value in zip(extra, clf([a["points"] for a in extra]), strict=True)
            }
        )
    return result, set(hits.values())


def stream(split, job):
    if split == "final":
        return reserve.final_cases(job[0])
    if split == "untouched":
        return reserve.cases(job[0])
    if split == "blind":
        return records(
            job[0],
            work=confirmation.WORK,
            directory=confirmation.DIRECTORY,
            manifest=confirmation.MANIFEST,
        )
    if split == "sealed":
        return records(job[0])
    return iterator(split, job)


def release():
    raw = model.REGISTRATION.read_bytes()
    return (
        *selection.release(raw, model.parent.REGISTRATION.read_bytes()),
        model.pair_model.sha(raw),
    )


def regional_job(arg):
    cv2.setNumThreads(1)
    split, job = arg
    active = release()
    cache = WORK / "evaluation" / (split + "-" + "-".join(job) + ".json.gz")
    binding = [
        active[-1],
        digest(__file__),
        digest(evidence.__file__),
        digest(reserve.MANIFEST),
        digest(PRIOR / "held-out.json"),
    ]
    if cache.exists():
        entry = saved(cache)
        if entry["binding"] == binding:
            return entry["rows"]
    rows = []
    previous = model.parent.consensus.releases()
    for uid, img, roof, g, refs, clf, base in stream(split, job):
        v = checked_versions(img, roof, g, base, previous, active)
        n = damage = 0
        if clf is None:
            frame = model.optical.Aerial(img, roof, g)
            graph, guarded, pairs, real, votes = control_graph(frame, refs, previous)
            n = len(real)
            if real:
                choices = selection.prepare(frame, graph, guarded, active[1], pairs, votes)
                damage = control_losses(
                    graph, selection.resolve(guarded, choices, active[0]["policy"]), real
                )
        measures = evidence.compare(v, refs, roof, g, clf is None, clf, STAGES)
        for tier, result in measures.items():
            before, after = (layers(v[s])[tier] for s in ("v17.1", "v18"))
            result["adjustments"] = after["axisAdjustments"]
            live = {line["id"]: line for line in after["lines"]}
            for k in KINDS:
                changes = any(live[a["kept"]]["kind"] == k for a in after["axisAdjustments"])
                if changes:
                    _, old = decisions(before["lines"], refs, k, g, None)
                    _, new = decisions(after["lines"], refs, k, g, None)
                else:
                    old = new = set()
                result[k]["lostVsReview"] = sorted(old - new)
                result[k]["gainedVsReview"] = sorted(new - old)
            old15 = layers(v["v15"])[tier]["lines"]
            if before["lines"] != old15:
                states = [
                    decisions(rows, refs, "ridge", g, clf)[0]
                    for rows in (old15, before["lines"], after["lines"])
                ]
                result["extraRidges"] = {
                    i: states[2].get(i, "withdrawn")
                    for i, s in states[1].items()
                    if s == "wrong" and states[0].get(i) != "wrong"
                }
            else:
                result["extraRidges"] = {}
        city, ident = case_keys(job, [uid])[0]
        rows.append(
            dict(
                region=city,
                id=ident,
                area=job,
                split=split,
                surveyPairs=n,
                surveyLost=damage,
                **measures,
            )
        )
    compressed(cache, dict(binding=binding, rows=rows))
    print(split, job[0], len(rows), flush=True)
    return rows


def summarize(rows):
    out = dict(
        roofs=len(rows),
        surveyPairs=sum(r["surveyPairs"] for r in rows),
        surveyLost=sum(r["surveyLost"] for r in rows),
        totals=evidence.totals(rows, STAGES),
    )
    for tier, result in out["totals"].items():
        result["priorExtraRidges"] = dict(
            Counter(i for r in rows for i in r[tier]["extraRidges"].values())
        )
        result["methods"] = dict(Counter(a["basis"] for r in rows for a in r[tier]["adjustments"]))
        for k in KINDS:
            for f in ("lostVsReview", "gainedVsReview"):
                result[k][f] = sum(len(r[tier][k][f]) for r in rows)
    return out


def regional(workers):
    active = release()
    archive = PRIOR / "held-out-roofs.json.gz"
    old = read(PRIOR / "held-out.json")
    if (
        active[0]["parent"] != old["registration"]
        or digest(archive) != old["ledger"]
        or digest(reserve.MANIFEST) != active[0]["reservedGeography"]
        or digest(reserve.FINAL_MANIFEST) != active[0]["confirmationGeography"]
    ):
        raise ValueError("Earlier benchmark or sealed geography changed")
    roster = {(r["region"], r["id"]): r for r in saved(archive)}
    train = set(map(tuple, read(OLD / "fit.json")["ids"]))
    val = {
        tuple(i)
        for job in jobs("validation")
        for i in saved(WORK / "validation" / ("-".join(job) + ".json.gz"))["ids"]
    }
    if (
        train & val
        or fingerprint(train) != active[0]["training"]["trainIds"]
        or fingerprint(val) != active[0]["validation"]["ids"]
    ):
        raise ValueError("Physical training and validation identity mismatch")
    batch = [(s, j) for s in ("regression", "additional", "confirmation") for j in jobs(s)]
    batch += [("sealed", (t, "v17-bern")) for t in previous_reserve.TILES]
    batch += [("blind", (confirmation.TILE, "guard-bern"))] + [
        ("untouched", (t, "v18-bern")) for t in reserve.TILES
    ]
    batch += [("final", (t, "v18-final-bern")) for t in reserve.FINAL_TILES]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(regional_job, batch) for r in part]
    seen = set()
    for r in rows:
        key = (r["region"], r["id"])
        if key in seen | train | val:
            raise ValueError("Roof repeated across physical splits")
        seen.add(key)
        if r["split"] in ("untouched", "final"):
            if key in roster:
                raise ValueError("Reserved roof was previously tested")
        elif not prior_eval.previous_scores(r, roster.pop(key), STAGES[:-1]):
            raise ValueError(f"Previous per-roof decisions or metrics changed for {key}")
    if roster or digest(model.REGISTRATION) != active[-1]:
        raise ValueError("Incomplete replay or changed release")
    REPORT.mkdir(parents=True, exist_ok=True)
    ledger = REPORT / "held-out-roofs.json.gz"
    compressed(ledger, rows)
    oldrows = [r for r in rows if r["split"] not in ("untouched", "final")]
    fresh = [r for r in rows if r["split"] == "untouched"]
    final = [r for r in rows if r["split"] == "final"]
    result = dict(
        registration=active[-1],
        previous=old["ledger"],
        ledger=digest(ledger),
        sets={
            k: summarize(b)
            for k, b in (
                ("previous", oldrows),
                ("firstExtension", fresh),
                ("confirmation", final),
                ("all", rows),
            )
        },
        regions={
            c: summarize([r for r in oldrows if r["region"] == c]) for c in ("Bern", "Christchurch")
        },
    )
    atomic_json(REPORT / "held-out.json", result)
    print(
        "Scored",
        len(oldrows),
        "prior and",
        len(fresh),
        "first extension and",
        len(final),
        "new confirmation roofs",
        flush=True,
    )


def local():
    cv2.setNumThreads(1)
    prior = model.parent.consensus.releases()
    active = release()
    REPORT.mkdir(parents=True, exist_ok=True)
    for group in ("flagged-results", "human-edits"):
        src = read(PRIOR / (group + ".json"))
        if src["registration"] != active[0]["parent"]:
            raise ValueError("Signed or flagged replay version differs")
        out = []
        for q in src["roofs"]:
            directory = Path("data/scenes") / q["scene"]
            s = read(directory / "latest.json")
            if s["image_sha256"] != q["source"] or (
                "signed" in q and digest(directory / "review.json") != q["signed"]
            ):
                raise ValueError("Local image or annotation changed")
            obj = next(o for o in s["objects"] if o["id"] == q["object"])
            roof = Polygon(obj["ring"], obj.get("holes") or [])
            img = scenes.read_source(directory, s)
            g = scenes.grid(s)[1]
            base = model.pair_model.parent.predict(img, roof, g)
            v = checked_versions(img, roof, g, base, prior, active)
            entry = {k: q[k] for k in ("scene", "object", "address", "source")}
            entry["openDrawing"] = link(q["scene"], q["object"], model="axes")
            tier = v["v18"]["reviewCrests"]
            if group == "flagged-results":
                checks = (
                    "lines",
                    "apexes",
                    "disputedPairs",
                    "parallelResolutions",
                    "parallelChecks",
                )
                if q["gsd"] != g or any(
                    q["v17.1"][f] != v["v17.1"]["reviewCrests"][f] for f in checks
                ):
                    raise ValueError("The previous flagged drawing changed")
                remaining = {r["id"] for r in tier["lines"]}
                entry.update(
                    lines=q["lines"],
                    points=q["points"],
                    states={
                        **q["states"],
                        "v18": {(0,): "A", (1,): "B", (0, 1): "both", (): "neither"}[
                            tuple(i for i, k in enumerate(q["lines"]) if k in remaining)
                        ],
                    },
                    kinds=q["kinds"],
                    gsd=g,
                    v18=tier,
                )
            else:
                result = evidence.compare(v, q["refs"], roof, g, q["complete"], None, STAGES)
                for t in evidence.TIERS:
                    for k in KINDS:
                        if result[t][k]["v17.1"] != q[t][k]["v17.1"]:
                            raise ValueError("Signed baseline changed")
                entry.update(complete=q["complete"], signed=q["signed"], **result)
            out.append(entry)
        doc = dict(registration=active[-1], roofs=out)
        if group == "human-edits":
            doc["totals"] = evidence.totals(out, STAGES)
        atomic_json(REPORT / (group + ".json"), doc)
        print(group, len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--only", choices=("regional", "local"))
    args = p.parse_args()
    if args.only != "regional":
        local()
    if args.only != "local":
        regional(args.workers)

"""Tune bounded replacements on separate geometries, seal drawings, then read held-out marks."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import vicmap_junction_folds as junction
from .. import vicmap_long_folds as native
from .. import vicmap_optical_repairs as optics
from . import evaluate_vicmap_long_folds as ev
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as train
from .audit_vicmap_long_folds import OUT, WORK, human_refs
from .bench_roof_line_field import accumulated
from .evaluate_vicmap_junction_folds import coverage_audit

# Set before running development. Retain the identity option as an honest guard.
OPTIONS = {
    "deduplicate": dict(admit=1.01, margin=0.20, free=1.01, limit=0),
    "tight": dict(admit=0.53, margin=0.18, free=0.78, limit=2),
    "supported": dict(admit=0.43, margin=0.12, free=0.68, limit=3),
    "balanced": dict(admit=0.33, margin=0.07, free=0.57, limit=4),
    "context": dict(admit=0.25, margin=0.045, free=0.52, limit=5),
}


def metadata(roles):
    local = train.enrollment()
    surveys = [
        (k, {key: v for key, v in r.items() if key != "internalLines"})
        for k, r in train.swiss_roster()
        if k in roles
    ]
    return [a for k in roles for a in local.get(k, [])] + surveys


def paths_for(role, uid):
    return (
        WORK / "native" / role / (uid + ".npz"),
        WORK / "optical-strips" / role / (uid + ".npz"),
    )


def extend(job):
    cv2.setNumThreads(1)
    role, row = job
    base, dest = paths_for(role, row["id"])
    baseline = json.loads(
        (
            corpus.WORK
            / ("calibration-swiss" if role.startswith("ch-") else "baseline")
            / (row["id"] + ".json")
        ).read_bytes()
    )
    train_file = role in ("fit", "earlier", "tune", "ch-tune")
    case = ev.load_case(base, labels=train_file)
    g = case["g"]
    signature = (
        old.sha(base)
        + old.sha(Path(optics.__file__))
        + old.sha(Path(native.__file__))
        + old.sha(Path(__file__))
    )
    if dest.exists():
        with np.load(dest, allow_pickle=False) as existing:
            if str(existing["signature"]) == signature:
                return
    if role.startswith("ch-"):
        photo = trial.survey_image(row)
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    else:
        photo = trial.image(row)
        roof = Polygon(row["rings"][0], row["rings"][1:])
    attachments = baseline["attachments"]
    extra = optics.strip_candidates(photo, roof, g, attachments)
    obs = junction.Observation(photo, roof, g, case["prior"], attachments, old.incumbent()["edge"])
    desc = native.NativeCreases(photo, roof, g, obs, case["prior"], attachments)
    if len(extra):
        # Long strips can end at the edge of a shadow. Offer the two structural ends as
        # alternatives, keeping holes, panels and unrelated boundaries out of the search.
        from shapely import covers, linestrings

        allowed = roof.buffer(0.025 / g)
        for a in attachments:
            if a.get("ring"):
                poly = Polygon(a["ring"], a.get("holes", []))
                if poly.is_valid:
                    allowed = allowed.difference(poly.buffer(-0.06 / g))
        anchors = np.vstack((obs.corners.points, desc.interior))
        snapped = native.snap_runs(extra[:60], anchors, roof, g)
        if len(snapped):
            extra = native.pack_paths(
                np.concatenate([extra, snapped[covers(allowed, linestrings(snapped))]]), g
            )

    def keys(ps):
        return [
            tuple(sorted(tuple(p) for p in line)) for line in np.rint(ps * g / 0.14).astype(int)
        ]

    used = set(keys(case["paths"]))
    extra = extra[[i for i, k in enumerate(keys(extra)) if k not in used]]
    feats = []
    for start in range(0, len(extra), 128):
        batch = extra[start : start + 128]
        x = obs.describe(batch)
        feats.append(
            np.column_stack((x, desc.describe(batch), junction.probabilities(train.base_head(), x)))
        )
    width = case["x"].shape[1]
    x = np.vstack(feats).astype("float32") if feats else np.empty((0, width), "float32")
    if not np.isfinite(x).all():
        raise ValueError("Invalid optical evidence")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, paths=extra, x=x, signature=signature)
    tmp.replace(dest)


def joined(role, uid, labels=False):
    base, extra = paths_for(role, uid)
    case = ev.load_case(base, labels=labels)
    with np.load(extra, allow_pickle=False) as more:
        for k in ("x", "paths"):
            a, b = case[k], more[k]
            case[k] = np.concatenate((a, b)) if len(a) and len(b) else (a if len(a) else b)
    return case


def develop_one(job):
    role, uid, arm = job
    c = joined(role, uid, labels=True)
    g = c["g"]
    truth = ev.refgroups(c["truth"], c["kinds"], g)
    neg = (c["truth"][c["kinds"] == 0] * g).tolist()
    p, q = ev.predicted(c, arm)
    base_dir = "calibration-swiss" if role == "ch-tune" else "baseline"
    baseline = json.loads((corpus.WORK / base_dir / (uid + ".json")).read_bytes())["lines"]
    lines = dict(swiss=baseline, inherited=c["prior"])
    lines.update(
        {
            k: optics.repair(c["prior"], c["paths"], p, q, g, v, c["route"])
            for k, v in OPTIONS.items()
        }
    )
    cache = {}
    scores = {}
    for k, ls in lines.items():
        sig = json.dumps([(a["kind"], a["points"]) for a in ls])
        if sig not in cache:
            cache[sig] = ev.markscores(truth, ls, g, role == "ch-tune", neg)[1]
        scores[k] = cache[sig]
    return scores


def materialize(groups, workers):
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(extend, groups, chunksize=1))


def calibrate(workers):
    jobs = metadata(("earlier", "fit", "tune", "ch-tune"))
    materialize(jobs, workers)
    fold = ev.cross_splits()
    groups = {"localCrossFit": [], "localTuning": [], "surveyTuning": []}
    for role, row in jobs:
        uid = row["id"]
        target = {"tune": "localTuning", "ch-tune": "surveyTuning"}.get(role, "localCrossFit")
        groups[target].append(
            (role, uid, "cross-" + str(fold[uid]) if target == "localCrossFit" else "vicmap")
        )
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, jobs in groups.items():
            scores = list(pool.map(develop_one, jobs, chunksize=1))
            results[key] = {k: accumulated(q[k] for q in scores) for k in scores[0]}

    def benefit(m):
        return (
            0.51 * m["matched"] / max(1, m["marked"])
            + 0.40 * m["coveredM"] / max(1, m["markedM"])
            + 0.09 * m["full"] / max(1, m["marked"])
            - 0.19 * (m["confirmedFalse"] + m["markedNonfoldHits"]) / max(1, m["marked"])
        )

    def rank(k):
        survey = results["surveyTuning"]
        growth = max(0, survey[k]["confirmedFalse"] - survey["swiss"]["confirmedFalse"])
        value = sum(
            w * benefit(results[s][k])
            for s, w in [("localCrossFit", 0.55), ("localTuning", 0.18), ("surveyTuning", 0.27)]
        )
        return (-growth, value)

    chosen = max(OPTIONS, key=rank)
    corpus.save(
        OUT / "repair-policy.json",
        dict(
            selected=chosen,
            policy=OPTIONS[chosen],
            options=OPTIONS,
            results=results,
            crossFit=old.sha(WORK / "cross-fit.json"),
            training=old.sha(OUT / "training.json"),
            engine=old.sha(Path(optics.__file__)),
            criterion="First minimise any increase in false lines over released Swiss on complete development roofs. Then maximise weighted typed hits, metres, full lines and confirmed error cost on out-of-fold local / separate local development / Swiss development (0.55/0.18/0.27).",
        ),
    )
    print(
        "Selected",
        chosen,
        {
            s: (x[chosen]["missed"], x[chosen]["confirmedFalse"], x[chosen]["coveredM"])
            for s, x in results.items()
        },
        flush=True,
    )


def freeze(workers):
    jobs = metadata(("human", "check", "ch-check"))
    materialize(jobs, workers)
    card = json.loads((OUT / "repair-policy.json").read_bytes())
    if (
        old.sha(Path(optics.__file__)) != card["engine"]
        or old.sha(OUT / "training.json") != card["training"]
    ):
        raise ValueError("Repair policy changed")
    rows, pools = [], []
    for role, row in jobs:
        uid = row["id"]
        c = joined(role, uid)
        chip = row["image"]["sha256"] if role.startswith("ch-") else row["chipSha256"]
        for arm in ("vicmap", "control"):
            p, q = ev.predicted(c, arm)
            lines = optics.repair(c["prior"], c["paths"], p, q, c["g"], card["policy"], c["route"])
            rows.append(
                dict(role=role, id=uid, arm=arm + "-repair", g=c["g"], chip=chip, lines=lines)
            )
        if role == "human":
            pools.append(dict(id=uid, paths=c["paths"].round(6).tolist()))
    corpus.jsonl(OUT / "repair-drawings.jsonl", rows)
    corpus.jsonl(WORK / "repair-candidates.jsonl", pools)
    corpus.save(OUT / "repair-seal.json", {k: old.sha(p) for k, p in seal_files().items()})
    print("Sealed drawings on", len(jobs), "roofs", flush=True)


def seal_files():
    return {
        "training": OUT / "training.json",
        "policy": OUT / "repair-policy.json",
        "predictions": OUT / "repair-drawings.jsonl",
        "candidates": WORK / "repair-candidates.jsonl",
        "engine": Path(optics.__file__),
        "inference": Path(__file__),
        "firstTrial": OUT / "seal.json",
    }


def judge():
    seal = json.loads((OUT / "repair-seal.json").read_bytes())
    if any(old.sha(p) != seal[k] for k, p in seal_files().items()):
        raise ValueError("Changed frozen drawing, model or policy")
    local = {r["id"]: r for _, r in metadata(("check", "human"))}
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    survey = {
        r["id"]: r
        for r in corpus.records(corpus.SURVEY / "calibration.jsonl")
        if r["source"] == "Swiss roof survey"
    }
    pools = {r["id"]: r["paths"] for r in corpus.records(WORK / "repair-candidates.jsonl")}
    counts, detail, audits = {}, [], []
    for a in corpus.records(OUT / "repair-drawings.jsonl"):
        uid, role, arm, g = (a[k] for k in ("id", "role", "arm", "g"))
        neg = []
        if role == "human":
            truth = human_refs(local[uid], refs[uid])
            complete = refs[uid]["foldsComplete"]
        elif role == "check":
            labels = train.marks("check")[uid]
            truth = [m for m in labels if m["kind"] != "none"]
            neg = [(np.array(m["points"]) * g).tolist() for m in labels if m["kind"] == "none"]
            complete = False
        else:
            truth = [m for m in survey[uid]["internalLines"] if m["kind"] in native.KINDS]
            complete = True
        chip = survey[uid]["image"]["sha256"] if role == "ch-check" else local[uid]["chipSha256"]
        if a["chip"] != chip:
            raise ValueError("Images differ")
        real = {
            k: [(np.array(t["points"]) * g).tolist() for t in truth if t["kind"] == k]
            for k in native.KINDS
        }
        types, total = ev.markscores(real, a["lines"], g, complete, neg)
        items = counts.setdefault(role, {}).setdefault(arm, [])
        items.extend(types.values())
        items.append({"markedNonfoldHits": total["markedNonfoldHits"]})
        detail.extend(dict(role=role, id=uid, arm=arm, kind=k, **v) for k, v in types.items())
        if role == "human" and arm == "vicmap-repair":
            audits.extend(coverage_audit(uid, truth, a["lines"], pools[uid], g))
    summary = json.loads((OUT / "scores.json").read_bytes())
    for role, arms in counts.items():
        summary[role].update({k: accumulated(v) for k, v in arms.items()})
    hist = json.loads((OUT / "cohort-results.json").read_bytes())
    by_id = {(r["id"], r["mark"]): r["state"] for r in audits}
    for r in hist["records"]:
        r["repair"] = by_id[r["id"], r["mark"]]
    hist["repairCounts"] = {
        k: dict(Counter(r["repair"] for r in hist["records"] if r["group"] == k))
        for k in ("long", "selector")
    }
    hist["all83Repair"] = dict(Counter(r["state"] for r in audits))
    corpus.save(OUT / "repair-cohorts.json", hist)
    corpus.save(OUT / "comparison.json", summary)
    with (OUT / "repair-per-roof.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=detail[0].keys())
        w.writeheader()
        w.writerows(detail)
    print(
        "Held-out",
        {k: v["vicmap-repair"] for k, v in summary.items()},
        hist["repairCounts"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "judge", "all"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.mode in ("calibrate", "all"):
        calibrate(args.workers)
    if args.mode in ("freeze", "all"):
        freeze(args.workers)
    if args.mode in ("judge", "all"):
        judge()

"""Choose a whole-roof drawing policy on development roofs and score sealed local predictions."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import vicmap_junction_folds as previous
from .. import vicmap_long_folds as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as train
from .audit_vicmap_long_folds import OUT, WORK, human_refs, prior_file
from .bench_roof_line_field import accumulated, scored
from .evaluate_vicmap_junction_folds import coverage_audit
from .fit_mooroolbark_vicmap import seed
from .notched_surface_results import human_false

POLICIES = {
    "cautious": dict(priorBonus=0.20, retain=0.31, minNew=[0.44, 0.49, 0.47], limit=9),
    "balanced": dict(priorBonus=0.16, retain=0.24, minNew=[0.31, 0.38, 0.36], limit=13),
    "continuous": dict(priorBonus=0.12, retain=0.18, minNew=[0.22, 0.30, 0.26], limit=17),
    "wider": dict(priorBonus=0.10, retain=0.14, minNew=[0.16, 0.24, 0.20], limit=20),
    "image-first": dict(priorBonus=0.045, retain=0.20, minNew=[0.30, 0.36, 0.30], limit=15),
}


@lru_cache(maxsize=9)
def heads(name):
    card = json.loads((OUT / "training.json").read_bytes())
    p = OUT / (name + "-weights.npz") if name in ("control", "vicmap") else WORK / (name + ".npz")
    expected = (
        card["checkpoints"][name]["sha256"]
        if name in ("control", "vicmap")
        else json.loads((WORK / "cross-fit.json").read_bytes())[name]["sha256"]
    )
    if old.sha(p) != expected or card["engine"] != old.sha(Path(model.__file__)):
        raise ValueError("Changed engine or learned weights")
    with np.load(p, allow_pickle=False) as a:
        return [
            {k[len(prefix) :]: a[k] for k in a.files if k.startswith(prefix)}
            for prefix in ("type_", "end_")
        ]


def load_case(path, labels=False):
    with np.load(path, allow_pickle=False) as a:
        n = int(a["count"])
        case = dict(
            paths=a["paths"][:n],
            x=a["x"][:n],
            prior=json.loads(str(a["prior"])),
            g=float(a["g"]),
            route=str(a["route"]),
        )
        if labels:
            case.update(truth=a["truth"], kinds=a["kinds"])
        elif a["truth"].size or len(a["paths"]) != n:
            raise ValueError("Evaluation input contains a training segment")
    return case


def predicted(c, name):
    tw, ew = heads(name)
    x = c["x"]
    if not len(x):
        return np.empty((0, 4)), np.zeros(0)
    return previous.probabilities(tw, x), train.endpoint_score(ew, x)


def refgroups(truth, kinds, g):
    return {k: (truth[kinds == i] * g).tolist() for i, k in enumerate(model.KINDS, 1)}


def markscores(truth, pred, g, complete, neg=()):
    out = {}
    for k, m in scored(truth, pred, g).items():
        typed = [line for line in pred if line["kind"] == k]
        false = human_false(truth, typed, g, complete)
        out[k] = {h: v for h, v in m.items() if h not in ("false", "unsupportedM")} | false
    total = accumulated(out.values())
    total["markedNonfoldHits"] = (
        len(line_match_pairs(list(neg), [(np.array(line["points"]) * g).tolist() for line in pred]))
        if len(neg)
        else 0
    )
    return out, total


def overlaps(a, b):
    return (
        a["frame"] == b["frame"]
        or a["cell"] == b["cell"]
        or bool({(x, y) for x, y, _ in a["tiles"]} & {(x, y) for x, y, _ in b["tiles"]})
    )


def cross_splits():
    groups = train.enrollment()
    rows = [r for _, r in groups["earlier"] + groups["fit"]]
    components = []
    for row in rows:
        hit = [g for g in components if any(overlaps(r, row) for r in g)]
        components = [g for g in components if g not in hit]
        components.append([row, *[r for g in hit for r in g]])
    ordered = sorted(components, key=lambda g: seed(min(r["id"] for r in g)))
    return {r["id"]: j % 4 for j, gr in enumerate(ordered) for r in gr}


def cross_fold(job):
    name, files, removed = job
    used = [p for p in files if p.stem not in removed]
    path = WORK / (name + ".npz")
    entry = train.fit(used, True, path)
    return name, dict(heldOut=sorted(removed), sha256=entry["sha256"])


def dev_one(job):
    path, arm = job
    c = load_case(path, True)
    p, q = predicted(c, arm)
    truth = refgroups(c["truth"], c["kinds"], c["g"])
    neg = (c["truth"][c["kinds"] == 0] * c["g"]).tolist()
    complete = path.parent.name == "ch-tune"
    out = {}
    cache = {}
    for name, option in [("previous", None), *POLICIES.items()]:
        drawn = (
            c["prior"]
            if not option
            else model.decode(c["prior"], c["paths"], p, q, c["g"], option, c["route"])
        )
        signature = json.dumps([(i["kind"], i["points"]) for i in drawn])
        if signature not in cache:
            cache[signature] = markscores(truth, drawn, c["g"], complete, neg)[1]
        out[name] = cache[signature]
    return out


def calibrate(workers):
    cfg = json.loads((OUT / "training.json").read_bytes())
    paths = {
        k: [WORK / "native" / k / (uid + ".npz") for uid in ids] for k, ids in cfg["roofs"].items()
    }
    fold = cross_splits()
    fitpaths = sum([paths[k] for k in ("fit", "earlier", "ch-train", "ch-extra")], [])
    jobs = [
        ("cross-" + str(i), fitpaths, {uid for uid, index in fold.items() if index == i})
        for i in range(4)
    ]
    with ProcessPoolExecutor(min(workers, 4)) as pool:
        cross = dict(pool.map(cross_fold, jobs))
    corpus.save(WORK / "cross-fit.json", cross)
    groups = {
        "localCrossFit": [
            (p, "cross-" + str(fold[p.stem])) for p in paths["fit"] + paths["earlier"]
        ],
        "localTuning": [(p, "vicmap") for p in paths["tune"]],
        "surveyTuning": [(p, "vicmap") for p in paths["ch-tune"]],
    }
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        for group, j in groups.items():
            values = list(pool.map(dev_one, j, chunksize=2))
            results[group] = {k: accumulated(v[k] for v in values) for k in values[0]}

    def utility(m):
        return (
            0.54 * m["matched"] / max(1, m["marked"])
            + 0.40 * m["coveredM"] / max(1, m["markedM"])
            + 0.12 * m["full"] / max(1, m["marked"])
            - 0.18 * (m["confirmedFalse"] + m["markedNonfoldHits"]) / max(1, m["marked"])
        )

    def rank(k):
        return (
            results["surveyTuning"][k]["confirmedFalse"]
            <= results["surveyTuning"]["previous"]["confirmedFalse"],
            sum(
                w * utility(results[group][k])
                for group, w in [
                    ("localCrossFit", 0.53),
                    ("localTuning", 0.18),
                    ("surveyTuning", 0.29),
                ]
            ),
        )

    selected = max(POLICIES, key=rank)
    corpus.save(
        OUT / "policy.json",
        dict(
            selected=selected,
            policy=POLICIES[selected],
            options=POLICIES,
            results=results,
            spatialCrossFit=cross,
            trainingSha=old.sha(OUT / "training.json"),
            criterion="Fixed score on typed hits, covered length, full spans and confirmed mistakes. Local out-of-fold / separate local development / Swiss development weights: 0.53 / 0.18 / 0.29. Prefer no increase in Swiss development false lines.",
        ),
    )
    print(
        "Selected",
        selected,
        {
            k: (v[selected]["missed"], v[selected]["confirmedFalse"], v[selected]["coveredM"])
            for k, v in results.items()
        },
        flush=True,
    )


def freeze(workers):
    roles = train.enrollment()
    roster = (
        roles["human"]
        + roles["check"]
        + [
            (k, {key: v for key, v in r.items() if key != "internalLines"})
            for k, r in train.swiss_roster()
            if k == "ch-check"
        ]
    )
    by_id = {r["id"]: r for _, r in roster}
    files = train.materialize(roster, workers)
    policy = json.loads((OUT / "policy.json").read_bytes())
    drawings = []
    pools = []
    for path in files:
        r = by_id[path.stem]
        c = load_case(path)
        role = path.parent.name
        chip = r["chipSha256"] if role != "ch-check" else r["image"]["sha256"]
        g = c["g"]
        for arm in ("vicmap", "control"):
            p, q = predicted(c, arm)
            lines = model.decode(c["prior"], c["paths"], p, q, g, policy["policy"], c["route"])
            drawings.append(dict(id=r["id"], role=role, arm=arm, chip=chip, g=g, lines=lines))
        if role == "human":
            pools.append(dict(id=r["id"], paths=c["paths"].round(6).tolist()))
        elif role == "check":
            raw = json.loads((corpus.WORK / "baseline" / (r["id"] + ".json")).read_bytes())
            drawings.append(
                dict(id=r["id"], role=role, arm="swiss", chip=chip, g=g, lines=raw["lines"])
            )
        else:
            raw = json.loads((corpus.WORK / "calibration-swiss" / (r["id"] + ".json")).read_bytes())
            drawings.append(
                dict(id=r["id"], role=role, arm="swiss", chip=chip, g=g, lines=raw["lines"])
            )
    corpus.jsonl(OUT / "sealed-drawings.jsonl", drawings)
    corpus.jsonl(WORK / "held-out-candidates.jsonl", pools)
    corpus.save(
        OUT / "seal.json",
        dict(
            weights={k: old.sha(OUT / (k + "-weights.npz")) for k in ("vicmap", "control")},
            training=old.sha(OUT / "training.json"),
            policy=old.sha(OUT / "policy.json"),
            predictions=old.sha(OUT / "sealed-drawings.jsonl"),
            candidates=old.sha(WORK / "held-out-candidates.jsonl"),
            humanPhotos={r["id"]: r["chipSha256"] for _, r in roles["human"]},
            freshLocalPhotos={r["id"]: r["chipSha256"] for _, r in roles["check"]},
            source=old.sha(Path(__file__)),
        ),
    )


def judge():
    seal = json.loads((OUT / "seal.json").read_bytes())
    for k, path in [
        ("training", OUT / "training.json"),
        ("policy", OUT / "policy.json"),
        ("predictions", OUT / "sealed-drawings.jsonl"),
        ("candidates", WORK / "held-out-candidates.jsonl"),
        ("source", Path(__file__)),
    ]:
        if old.sha(path) != seal[k]:
            raise ValueError("Changed frozen experiment")
    for k, s in seal["weights"].items():
        if old.sha(OUT / (k + "-weights.npz")) != s:
            raise ValueError("Changed weights")
    roles = train.enrollment()
    local = {r["id"]: r for _, r in roles["check"] + roles["human"]}
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    survey = {
        r["id"]: r
        for r in corpus.records(corpus.SURVEY / "calibration.jsonl")
        if r["source"] == "Swiss roof survey"
    }
    pools = {r["id"]: r["paths"] for r in corpus.records(WORK / "held-out-candidates.jsonl")}
    rows = corpus.records(OUT / "sealed-drawings.jsonl")
    rows.extend(
        dict(role="human", g=local[r["id"]]["g"], **r)
        for r in corpus.records(old.parent("drawings.jsonl"))
        if r["arm"] == "swiss"
    )
    rows.extend(
        dict(role="human", g=local[r["id"]]["g"], **r)
        for r in corpus.records(prior_file("drawings.jsonl"))
        if r["arm"] == "fieldwork-fill"
    )
    detail = []
    byarm = {}
    audits = []
    for a in rows:
        uid, role, arm, g = a["id"], a["role"], a["arm"], a["g"]
        neg = []
        if role == "human":
            ref = refs[uid]
            row = local[uid]
            truth = human_refs(row, ref)
            complete = ref["foldsComplete"]
            chip = row["chipSha256"]
        elif role == "check":
            row = local[uid]
            # Grade every visible check stroke, including ends outside the supplied eave.
            truth = train.marks("check")[uid]
            neg = [(np.array(q["points"]) * g).tolist() for q in truth if q["kind"] == "none"]
            truth = [q for q in truth if q["kind"] != "none"]
            complete = False
            chip = row["chipSha256"]
        else:
            ref = survey[uid]
            truth = [m for m in ref["internalLines"] if m["kind"] in model.KINDS]
            complete = True
            chip = ref["image"]["sha256"]
        if a["chip"] != chip:
            raise ValueError("Reference and prediction source differ")
        real = {
            k: [(np.array(m["points"]) * g).tolist() for m in truth if m["kind"] == k]
            for k in model.KINDS
        }
        types, total = markscores(real, a["lines"], g, complete, neg)
        # Sum raw type-level metres, then round once across roofs, as in the signed benchmark.
        counts = byarm.setdefault(role, {}).setdefault(arm, [])
        counts.extend(types.values())
        counts.append({"markedNonfoldHits": total["markedNonfoldHits"]})
        detail.extend(dict(role=role, id=uid, arm=arm, kind=k, **v) for k, v in types.items())
        if role == "human" and arm == "vicmap":
            audits += coverage_audit(uid, truth, a["lines"], pools[uid], g)
    totals = {k: {a: accumulated(v) for a, v in arms.items()} for k, arms in byarm.items()}
    sw = json.loads(old.parent("scores.json").read_bytes())["swiss"]["all"]
    prev = json.loads(prior_file("scores.json").read_bytes())["fieldwork-fill"]["all"]
    for arm, check in [("swiss", sw), ("fieldwork-fill", prev)]:
        if any(totals["human"][arm][k] != v for k, v in check.items()):
            raise ValueError("Historic scores did not reproduce")
    historical = json.loads((OUT / "historical-audit.json").read_bytes())
    indices = {(r["id"], r["mark"]): r for r in audits}
    out = []
    for r in historical["records"]:
        out.append({**r, "after": indices[r["id"], r["mark"]]["state"]})
    corpus.save(
        OUT / "cohort-results.json",
        dict(
            counts={
                k: dict(Counter(r["after"] for r in out if r["group"] == k))
                for k in ("long", "selector")
            },
            all83=dict(Counter(r["state"] for r in audits)),
            records=out,
        ),
    )
    corpus.save(OUT / "scores.json", totals)
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=detail[0].keys())
        w.writeheader()
        w.writerows(detail)
    print("Human", totals["human"], flush=True)
    print("Fresh", totals["check"], flush=True)
    print("Targeted", json.loads((OUT / "cohort-results.json").read_bytes())["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "judge", "all"])
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.mode in ("calibrate", "all"):
        calibrate(a.workers)
    if a.mode in ("freeze", "all"):
        freeze(a.workers)
    if a.mode in ("judge", "all"):
        judge()

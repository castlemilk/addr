"""Compare sealed drawings with signed, native-reference and independently surveyed folds."""

import csv
import json
from collections import Counter

import numpy as np

from .. import vicmap_fold_vectors as vectors
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import calibrate_vicmap_review_drawing as review_model
from . import evaluate_vicmap_long_folds as ev
from . import learn_vicmap_crossings as crossings
from . import merge_vicmap_fold_recovery as merge
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as fit
from . import recover_skipped_vicmap_folds as recover
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prev
from .audit_vicmap_long_folds import human_refs
from .bench_roof_line_field import accumulated
from .evaluate_vicmap_junction_folds import coverage_audit
from .fieldwork_native_fold_check import OUT, WORK
from .valley_span_metrics import measure

PARENT = corpus.SURVEY.parent / "runs" / "806a9a70141929b5"
ARMS = (
    "swiss",
    "previous",
    "field",
    "guarded",
    "recovery",
    "recovery-guarded",
    "local-recovery",
    "crossing",
    "crossing-guarded",
    "review",
    "review-bounded",
)


def frozen(name):
    p = PARENT / name
    if old.sha(p) != json.loads((PARENT / "manifest.json").read_bytes())["files"][name]:
        raise ValueError("Earlier evaluation record changed")
    return p


def annotated(truth, lines, g):
    result = {}
    for k in vectors.KINDS:
        ids = [i for i, r in enumerate(truth) if r["kind"] == k]
        marks = [(np.asarray(truth[i]["points"]) * g).tolist() for i in ids]
        typed = [line for line in lines if line["kind"] == k]
        ps = [(np.asarray(line["points"]) * g).tolist() for line in typed]
        assignment = dict(line_match_pairs(marks, ps))
        for j, i in enumerate(ids):
            m = measure([marks[j]], ps)
            result[i] = dict(
                matched=j in assignment,
                coveredM=round(m["coveredM"], 4),
                markedM=round(m["markedM"], 4),
                drawn=typed[assignment[j]]["points"] if j in assignment else None,
            )
    return result


def local_weights(marks):
    return [m for m in marks if m.get("use", True) and m["kind"] != "none"]


def compare():
    for name, inputs in (
        ("seal.json", fit.sealed()),
        ("addition-seal.json", recover.frozen()),
        ("carry-seal.json", merge.files()),
        ("crossing-seal.json", crossings.frozen()),
        ("review-seal.json", review_model.files()),
    ):
        if {k: old.sha(p) for k, p in inputs.items()} != json.loads((OUT / name).read_bytes()):
            raise ValueError(f"Unsealed inference in {name}")
    roster = {r["id"]: (k, r) for k, r in train.prepared()["check"]}
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    survey = {
        r["id"]: r
        for r in corpus.records(corpus.SURVEY / "calibration.jsonl")
        if r["source"] == "Swiss roof survey"
    }
    review = json.loads((OUT / "fieldwork.json").read_bytes())
    if review["trainingEligible"] or review["roofId"] not in refs:
        raise ValueError("Expected an evaluation-only Fieldwork drawing")
    if any(
        review["roofId"] in v
        for k, v in json.loads((OUT / "field-training.json").read_bytes())["roofs"].items()
        if k != "check"
    ):
        raise ValueError("Evaluation roof used to fit or tune")
    historical = json.loads(frozen("historical-audit.json").read_bytes())["records"]
    pools = {
        file: {r["id"]: r["paths"] for r in corpus.records(WORK / file)}
        for file in ("held-out-pool.jsonl", "addition-pool.jsonl")
    }
    arm_pools = {
        a: "held-out-pool.jsonl" if a in ("field", "guarded") else "addition-pool.jsonl"
        for a in ARMS[2:]
    }
    rows = [
        r
        for filename in (
            "drawings.jsonl",
            "addition-drawings.jsonl",
            "carry-drawings.jsonl",
            "crossing-drawings.jsonl",
            "review-drawings.jsonl",
        )
        for r in corpus.records(OUT / filename)
    ]
    rows.extend(
        dict(r, arm="previous")
        for r in corpus.records(frozen("sealed-drawings.jsonl"))
        if r["arm"] == "vicmap" and r["role"] in ("human", "check", "ch-check")
    )
    stats = {}
    byroof = []
    details = []
    identities = {}
    audit = {}
    native = []
    native_totals = {}
    for a in rows:
        uid, role, arm, g = a["id"], a["role"], a["arm"], a["g"]
        _, r = roster[uid]
        if fit.chip(role, r) != a["chip"]:
            raise ValueError("Wrong roof image")
        neg = []
        if role == "human":
            truth = human_refs(r, refs[uid])
            complete = refs[uid]["foldsComplete"]
        elif role in ("check", "added-check"):
            marks = prev.marks("check")[uid] if role == "check" else train.additions("check")[uid]
            truth = local_weights(marks)
            complete = False
            neg = [
                (np.asarray(q["points"]) * g).tolist()
                for q in marks
                if q.get("use", True) and q["kind"] == "none"
            ]
        else:
            truth = [q for q in survey[uid]["internalLines"] if q["kind"] in vectors.KINDS]
            complete = True
        ref = {
            k: [(np.asarray(q["points"]) * g).tolist() for q in truth if q["kind"] == k]
            for k in vectors.KINDS
        }
        ty, m = ev.markscores(ref, a["lines"], g, complete, neg)
        bucket = stats.setdefault(role, {}).setdefault(arm, [])
        bucket.extend(ty.values())
        bucket.append({"markedNonfoldHits": m["markedNonfoldHits"]})
        byroof.append(dict(role=role, id=uid, arm=arm, complete=complete, **m))
        details.extend(dict(role=role, id=uid, arm=arm, kind=k, **v) for k, v in ty.items())
        if role == "human":
            for j, v in annotated(truth, a["lines"], g).items():
                identities[uid, j, arm] = v
            if arm in arm_pools:
                pool = arm_pools[arm]
                key = (uid, pool, json.dumps(a["lines"], sort_keys=True))
                if key not in audit:
                    audit[key] = {
                        q["mark"]: q["state"]
                        for q in coverage_audit(uid, truth, a["lines"], pools[pool][uid], g)
                    }
                for j, mstate in audit[key].items():
                    identities[uid, j, arm]["state"] = mstate
        if uid == review["roofId"]:
            if review["sourceSha256"] != a["chip"]:
                raise ValueError("Different Fieldwork photo")
            trac = review["lines"]
            states = annotated(trac, a["lines"], g)
            for j, line in enumerate(trac):
                native.append(
                    dict(
                        arm=arm,
                        id=line["id"],
                        priorMark=line["priorMark"],
                        kind=line["kind"],
                        decision=line["decision"],
                        **states[j],
                    )
                )
            supported = [m for m in trac if m["decision"] == "approved"]
            for key, marked in [
                ("twoSupportedRidges", supported),
                ("includingProvisionalValley", trac),
            ]:
                local = {
                    k: [(np.asarray(q["points"]) * g).tolist() for q in marked if q["kind"] == k]
                    for k in vectors.KINDS
                }
                native_totals.setdefault(key, {})[arm] = ev.markscores(local, a["lines"], g, False)[
                    1
                ]
    scores = {role: {arm: accumulated(m) for arm, m in v.items()} for role, v in stats.items()}
    prior_scores = json.loads(frozen("final-scores.json").read_bytes())
    for role in ("human", "check", "ch-check"):
        if (
            scores[role]["swiss"] != prior_scores[role]["swiss"]
            or scores[role]["previous"] != prior_scores[role]["vicmap"]
        ):
            raise ValueError("Controls differ from the last signed comparison")
    result = []
    for row in historical:
        k = (row["id"], row["mark"])
        result.append(
            dict(
                row,
                models={a: identities[*k, a] for a in ARMS},
            )
        )
    summary = {}
    for group in ("long", "selector"):
        hist = [r for r in result if r["group"] == group]
        summary[group] = {}
        for arm in ARMS:
            hits = [r["models"][arm] for r in hist]
            summary[group][arm] = dict(
                marks=len(hits),
                drawn=sum(h["matched"] for h in hits),
                coveredM=round(sum(h["coveredM"] for h in hits), 4),
                markedM=round(sum(h["markedM"] for h in hits), 4),
                states=dict(Counter(h["state"] for h in hits if "state" in h)),
            )
    corpus.save(OUT / "scores.json", scores)
    corpus.save(OUT / "cohorts.json", dict(summary=summary, records=result))
    corpus.save(
        OUT / "native-comparison.json",
        dict(
            fieldwork=review["url"],
            scope="Partial independent AI review on the original Vicmap chip; human marks remain in their signed frame.",
            scores=native_totals,
            lines=native,
        ),
    )
    for name, data in [("per-roof.csv", byroof), ("per-kind.csv", details)]:
        with (OUT / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)
    print("HUMAN", scores["human"], flush=True)
    print("FOCUS", summary, flush=True)
    print("NATIVE", native_totals, flush=True)


if __name__ == "__main__":
    compare()

"""Score final drawings, one-to-one typed marks and the original discarded candidate cohort."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from . import draw_vicmap_fold_rescue as draw
from . import draw_vicmap_rescue_moves as moves
from . import evaluate_vicmap_fold_recovery as recovery
from . import evaluate_vicmap_junction_ends as refs
from . import evaluate_vicmap_ridge_stops as diagnostic
from . import mooroolbark_vicmap_corpus as corpus
from . import vicmap_junction_sources as sources
from . import vicmap_rescue_roofs as roofs
from .bench_roof_line_field import accumulated
from .vicmap_rescue_roofs import OUT, PARENT

ARMS = ("swiss", "vicmap", "previous", "revised")


def historical_rows():
    prev = {}
    for name in ("drawings.jsonl", "attachment-drawings.jsonl", "span-drawings.jsonl"):
        for r in corpus.records(sources.bound(PARENT, name)):
            if r["arm"] in ("swiss", "vicmap", "guarded"):
                prev[(r["id"], "previous" if r["arm"] == "guarded" else r["arm"])] = r
    return prev


def raw_source():
    return json.loads(sources.bound(roofs.source.PARENT, "long-lines.json").read_bytes())


def judge_rows(rows, folder, base_arm="revised"):
    historic = historical_rows()
    focus = {(r["id"], r["mark"]): r for r in raw_source()["records"]}
    raw_only = {
        a
        for a, r in focus.items()
        if r["candidate"]["reason"] == "raw candidate only"
        and not r["models"]["overlap-stops"]["matched"]
    }
    groups = roofs.roster()
    # Use each extra roof's own recorded source in all later independent confirmations.
    extra = groups["historic"]
    surveys = {
        r["id"]: r
        for f in ("test.jsonl", "calibration.jsonl")
        for r in corpus.records(corpus.SURVEY / f)
    }
    extra = extra + [
        (r["role"], sources.survey_row(surveys[r["id"]]))
        for r in rows
        if r["role"].startswith("ch-") and (r["id"], "previous") not in historic
    ]
    reference = refs.references(extra)
    if len(set(r["id"] for r in rows)) != len(rows) or set(reference) != {r["id"] for r in rows}:
        raise ValueError("Missing or duplicate held-out roof")
    by_set = defaultdict(lambda: defaultdict(list))
    by_type = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_roof = []
    ledger = []
    events = []
    for r in rows:
        uid, role, g = r["id"], r["role"], r["g"]
        r_role, marks, complete = reference[uid]
        if r_role != role:
            raise ValueError("Wrong reference role")
        if role.startswith("ch-") and r["chip"] != surveys[uid]["image"]["sha256"]:
            raise ValueError("Different survey photo")
        groups_for = [role]
        if role.startswith("ch-"):
            sample = "historic-survey" if (uid, "previous") in historic else "new-survey"
            groups_for.append(sample)
            groups_for.append(sample + ("-with-folds" if marks else "-without-folds"))
        if (uid, "previous") in historic:
            for a in ARMS[:3]:
                frozen = historic[uid, a]
                if frozen["chip"] != r["chip"] or frozen["lines"] != r[a]:
                    raise ValueError("A frozen control changed for " + uid)
        stats = {}
        annotations = {}
        for a in ARMS:
            ls = r[base_arm] if a == "revised" else r[a]
            types, total = draw.score(marks, complete, ls, g)
            stats[a] = total
            by_roof.append(dict(id=uid, role=role, arm=a, **total))
            for cohort in groups_for:
                by_set[cohort][a].extend(
                    [*types.values(), dict(markedNonfoldHits=total["markedNonfoldHits"])]
                )
                for k, val in types.items():
                    by_type[cohort][a][k].append(val)
            if role == "human":
                annotations[a] = recovery.annotated(marks, ls, g)
        if r.get("edits"):
            events.append(
                dict(
                    id=uid,
                    role=role,
                    edits=r["edits"],
                    delta={
                        k: round(stats["revised"][k] - stats["previous"][k], 4)
                        for k in ("missed", "confirmedFalse", "coveredM", "full", "unverifiedDrawn")
                    },
                )
            )
        if role != "human":
            continue
        for j, m in enumerate(marks):
            if m["kind"] not in draw.model.KINDS:
                continue
            original = focus.get((uid, j))
            pool = [line for line in r.get("ranked", []) if line["kind"] == m["kind"]]
            ids = diagnostic.pool_matches(
                np.asarray(m["points"]), [line["points"] for line in pool], g
            )
            ledger.append(
                dict(
                    id=uid,
                    mark=j,
                    kind=m["kind"],
                    points=np.asarray(m["points"]).tolist(),
                    chip=r["chip"],
                    rawOnly=(uid, j) in raw_only,
                    originalLong=bool(original),
                    previouslyMissing=bool(original and not annotations["previous"][j]["matched"]),
                    originalReason=original["candidate"]["reason"] if original else None,
                    shortlisted=len(ids),
                    matches=[pool[i] for i in ids],
                    arms={a: annotations[a][j] for a in ARMS},
                )
            )
    scores = {s: {a: accumulated(entries) for a, entries in v.items()} for s, v in by_set.items()}
    kinds = {
        s: {a: {k: accumulated(t) for k, t in v.items()} for a, v in vv.items()}
        for s, vv in by_type.items()
    }
    parent_scores = json.loads(sources.bound(PARENT, "scores.json").read_bytes())
    for cohort in set(parent_scores) & set(scores):
        for a, b in (("swiss", "swiss"), ("vicmap", "vicmap"), ("previous", "guarded")):
            if scores[cohort][a] != parent_scores[cohort][b]:
                raise ValueError("Previous scores changed " + cohort + "/" + a)
    cohorts = {}
    for name, selected in [
        ("discarded16", [q for q in ledger if q["rawOnly"]]),
        ("outstanding29", [q for q in ledger if q["previouslyMissing"]]),
        ("all83", ledger),
    ]:
        cohorts[name] = {}
        for a in ARMS:
            cohort = [q["arms"][a] for q in selected]
            cohorts[name][a] = dict(
                marked=len(cohort),
                missed=sum(not x["matched"] for x in cohort),
                coveredM=round(sum(x["coveredM"] for x in cohort), 4),
                markedM=round(sum(x["markedM"] for x in cohort), 4),
            )
    if len(raw_only) != 16 or cohorts["outstanding29"]["previous"]["marked"] != 29:
        raise ValueError("Original long cohorts changed")
    corpus.save(folder / "scores.json", scores)
    corpus.save(folder / "by-type.json", kinds)
    corpus.save(folder / "long-lines.json", dict(cohorts=cohorts, records=ledger))
    corpus.save(folder / "changes.json", events)
    with (folder / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=by_roof[0])
        w.writeheader()
        w.writerows(by_roof)
    print(
        "Whole drawings",
        {
            c: [
                (
                    a,
                    scores[c][a]["missed"],
                    scores[c][a]["confirmedFalse"],
                    scores[c][a]["coveredM"],
                )
                for a in ("previous", "revised")
            ]
            for c in ("human", "historic-survey", "new-survey")
        },
        flush=True,
    )
    print(
        "Discarded",
        cohorts["discarded16"],
        "correct type shortlisted",
        sum(q["rawOnly"] and q["shortlisted"] > 0 for q in ledger),
        flush=True,
    )


def run():
    if draw.bound() != json.loads(
        (OUT / "seal.json").read_bytes()
    ) or moves.bindings() != json.loads((OUT / "move-seal.json").read_bytes()):
        raise ValueError("Unsealed predictions")
    judge_rows(corpus.records(OUT / "move-drawings.jsonl"), OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", action="store_true")
    if parser.parse_args().endpoints:
        from . import guard_vicmap_fold_endpoints as stops

        if stops.bindings() != json.loads(
            (stops.FINAL / "seal.json").read_bytes()
        ) or moves.bindings() != json.loads((OUT / "move-seal.json").read_bytes()):
            raise ValueError("Unsealed end checks or parent")
        judge_rows(corpus.records(stops.FINAL / "drawings.jsonl"), stops.FINAL)
    else:
        run()

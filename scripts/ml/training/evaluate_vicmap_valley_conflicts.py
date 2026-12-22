"""Judge frozen final drawings and the 30 missed lines. All model arms use identical registered marks."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np
from shapely.geometry import LineString, Point

from .. import vicmap_valley_conflicts as model
from . import draw_vicmap_valley_attachments as final
from . import evaluate_vicmap_fold_recovery as judge
from . import evaluate_vicmap_junction_ends as references
from . import evaluate_vicmap_long_folds as grade
from . import guard_vicmap_valley_span as guard
from . import mooroolbark_vicmap_corpus as corpus
from . import vicmap_junction_sources as sources
from . import vicmap_valley_conflict_data as data
from .bench_roof_line_field import accumulated
from .valley_span_metrics import measure
from .vicmap_valley_conflict_data import OUT, PARENT

ARMS = ("swiss", "vicmap", "previous", "joint", "attachment", "guarded")
FOCUS = "0ead4a2d63f58042"
MARK = 5
OLD_SURVEY = ("ch-check", "ch-fresh", "ch-additional", "ch-stop-fresh", "ch-overlap-fresh")


def sanity():
    if final.pilot.bindings() != json.loads(
        (OUT / "seal.json").read_bytes()
    ) or final.bindings() != json.loads((OUT / "attachment-seal.json").read_bytes()):
        raise ValueError("Predictions changed before evaluation")


def run():
    sanity()
    if guard.bindings() != json.loads((OUT / "span-seal.json").read_bytes()):
        raise ValueError("Span confirmation changed")
    stage = data.roster()
    extra = [
        *data.junction_gate.extra()[1],
        *data.pilot.roster()[-1],
        *data.parent_model.fresh(),
        *stage["fresh"],
        *final.additional.extra()[1],
        *guard.new_roofs(),
    ]
    refs = references.references(extra)
    arms = corpus.records(OUT / "drawings.jsonl") + corpus.records(
        OUT / "attachment-drawings.jsonl"
    )
    arms.extend(corpus.records(OUT / "span-drawings.jsonl"))
    ids = {(r["id"], r["arm"]) for r in arms}
    if len(arms) != len(ids) or ids != {(uid, a) for uid in refs for a in ARMS}:
        raise ValueError("Missing or duplicate drawing")
    signed = json.loads(sources.bound(PARENT, "long-lines.json").read_bytes())
    long = {(q["id"], q["mark"]): q for q in signed["records"]}
    outstanding = {i for i, q in long.items() if not q["models"]["overlap-stops"]["matched"]}
    if len(outstanding) != 30 or (FOCUS, MARK) not in outstanding:
        raise ValueError("Outstanding cohort changed")
    rows = []
    totals = defaultdict(lambda: defaultdict(list))
    cases = defaultdict(dict)
    detail = {}
    edits = defaultdict(Counter)
    outcomes = []
    for r in arms:
        uid, a, g = r["id"], r["arm"], r["g"]
        role, marks, complete = refs[uid]
        if r["role"] != role:
            raise ValueError("Mislabeled roof")
        target = {
            k: [(np.asarray(t["points"]) * g).tolist() for t in marks if t["kind"] == k]
            for k in model.KINDS
        }
        neg = [(np.asarray(t["points"]) * g).tolist() for t in marks if t["kind"] == "none"]
        by, score = grade.markscores(target, r["lines"], g, complete, neg)
        totals[role][a].extend([*by.values(), dict(markedNonfoldHits=score["markedNonfoldHits"])])
        rows.append(dict(id=uid, role=role, arm=a, **score))
        if a == "guarded":
            edits[role].update(
                roofs=1,
                avoidedShortenings=r["spanVetoes"],
                changedRoofs=int(bool(r["edits"])),
                replacements=len(r["edits"]),
                eligible=int(r.get("attachmentOpportunities", 0) > 0),
            )
            for e in r["edits"]:
                cross = LineString(np.asarray(e["crossAfter"]["points"]) * g)
                vp = np.asarray(e["valley"]["points"]) * g
                gap = min(cross.distance(Point(p)) for p in vp)
                if (
                    gap > 0.001
                    or model.graph.conflicts(
                        model.path(e["valley"]), model.path(e["crossAfter"]), g
                    )
                    or e["duplicateIndex"] == e["crossIndex"]
                ):
                    raise ValueError("Unresolved final geometry")
                outcomes.append(
                    dict(
                        id=uid,
                        role=role,
                        action=e["action"],
                        variant=e.get("variant"),
                        joinGapM=gap,
                        ridgeOrHip=e["crossAfter"]["kind"],
                        retainedCross=e["crossBefore"]["points"] == e["crossAfter"]["points"],
                    )
                )
        if role == "human":
            ann = judge.annotated(marks, r["lines"], g)
            for index, x in ann.items():
                if (uid, index) in long:
                    cases[uid, index][a] = x
            if uid == FOCUS:
                val = ann[MARK]
                matched = val["drawn"]
                edit = next(
                    (
                        e
                        for e in r["edits"]
                        if matched is not None and np.allclose(e["valley"]["points"], matched)
                    ),
                    None,
                )
                ref = marks[MARK]["points"]
                matched_metric = measure(
                    [(np.asarray(ref) * g).tolist()],
                    [(np.asarray(matched) * g).tolist()] if matched is not None else [],
                )
                detail[a] = dict(
                    mark=MARK,
                    reference=np.asarray(ref).tolist(),
                    signed=val,
                    drawnLengthM=round(model.length(np.asarray(matched), g), 4)
                    if matched is not None
                    else None,
                    full=bool(matched_metric["whole"]),
                    matchingEdit=edit,
                    edits=r["edits"],
                    registeredPhoto=r["chip"],
                    g=g,
                )
    scores = {k: {a: accumulated(v) for a, v in dd.items()} for k, dd in totals.items()}
    historical = json.loads(sources.bound(PARENT, "scores.json").read_bytes())
    for k in scores.keys() - {"ch-compound-fresh", "ch-attachment-fresh", "ch-span-fresh"}:
        for arm, old_name in [
            ("swiss", "swiss"),
            ("vicmap", "vicmap"),
            ("previous", "overlap-stops"),
        ]:
            if scores[k][arm] != historical[k][old_name]:
                raise ValueError(f"Historical control mismatch for {k}, {arm}")
    for name, keys in [
        ("historical-survey", OLD_SURVEY),
        ("all-new-survey", ("ch-compound-fresh", "ch-attachment-fresh", "ch-span-fresh")),
    ]:
        scores[name] = {a: accumulated([scores[k][a] for k in keys]) for a in ARMS}
    cohort = {}
    for group, ids in [
        ("outstanding30", outstanding),
        ("other29", outstanding - {(FOCUS, MARK)}),
        ("original31", set(long)),
    ]:
        cohort[group] = {}
        for a in ARMS:
            ss = [cases[i][a] for i in ids]
            cohort[group][a] = dict(
                marked=len(ss),
                missed=sum(not q["matched"] for q in ss),
                coveredM=round(sum(q["coveredM"] for q in ss), 4),
                markedM=round(sum(q["markedM"] for q in ss), 4),
            )
    by_id = {(q["id"], q["arm"]): q for q in rows}
    for outcome in outcomes:
        uid = outcome["id"]
        a = by_id[uid, "guarded"]
        b = by_id[uid, "previous"]
        outcome["roofDelta"] = {
            n: round(a[n] - b[n], 4) for n in ("missed", "confirmedFalse", "coveredM", "full")
        }
    changed = [
        dict(
            id=uid,
            mark=j,
            kind=long[uid, j]["kind"],
            before=val["previous"],
            after=val["guarded"],
        )
        for (uid, j), val in cases.items()
        if val["previous"]["matched"] != val["guarded"]["matched"]
    ]
    corpus.save(OUT / "scores.json", scores)
    corpus.save(
        OUT / "long-lines.json",
        dict(
            cohorts=cohort,
            changed=changed,
            records=[
                dict(
                    id=uid,
                    mark=j,
                    kind=long[uid, j]["kind"],
                    outstanding=(uid, j) in outstanding,
                    arms=q,
                )
                for (uid, j), q in cases.items()
            ],
        ),
    )
    corpus.save(OUT / "actions.json", dict(sets=edits, outcomes=outcomes))
    corpus.save(OUT / "cambridge.json", dict(id=FOCUS, results=detail))
    with (OUT / "per-roof.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(
        "24 Cambridge",
        detail["guarded"]["signed"],
        "full",
        detail["guarded"]["full"],
        flush=True,
    )
    print("Outstanding", cohort["outstanding30"]["guarded"], "Changes", dict(edits), flush=True)


if __name__ == "__main__":
    run()

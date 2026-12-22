"""Open references only after final drawings are sealed and grade both controls on identical roofs."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import vicmap_junction_ends as model
from . import check_vicmap_junction_edits as acceptance
from . import draw_vicmap_junction_ends as trial
from . import evaluate_vicmap_fold_recovery as judge
from . import fit_vicmap_junction_ends as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from . import vicmap_junction_sources as sources
from .audit_vicmap_long_folds import human_refs
from .bench_roof_line_field import accumulated
from .fit_mooroolbark_vicmap import seed
from .vicmap_junction_sources import OUT, PARENT


def verify():
    if json.loads((OUT / "seal.json").read_bytes()) != {
        k: old.sha(p) for k, p in trial.signatures().items()
    }:
        raise ValueError("Predictions or weights changed before the judge")


def references(extra_roofs=()):
    survey = {
        r["id"]: r
        for file in ("calibration.jsonl", "test.jsonl")
        for r in corpus.records(corpus.SURVEY / file)
    }
    humans = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    result = {}
    for role, r in [*sources.groups()["check"], *extra_roofs]:
        uid = r["id"]
        if role == "human":
            marks = human_refs(r, humans[uid])
            complete = humans[uid]["foldsComplete"]
        elif role in ("check", "added-check"):
            weak = prior.marks("check")[uid] if role == "check" else train.additions("check")[uid]
            marks = [q for q in weak if q.get("use", True)]
            complete = False
        else:
            photo = survey[uid]
            if r["image"]["sha256"] != photo["image"]["sha256"]:
                raise ValueError("Survey reference in different camera frame")
            marks = [m for m in photo["internalLines"] if m["kind"] in model.KINDS]
            complete = True
        result[uid] = (role, marks, complete)
    return result


def changes(edits, g):
    counts = Counter()
    for e in edits:
        m = np.asarray(e["arms"]).reshape(2, 2)
        if m.all() or m.sum() < 2:
            raise ValueError("Invalid new crossing")
        pt = np.array(e["junction"])
        drawn = e["drawn"]
        for line, keep in zip(drawn, [v for v in m if v.any()], strict=True):
            p = np.asarray(line["points"])
            if keep.sum() == 1 and np.min(np.linalg.norm(p - pt, axis=1)) * g > 0.0001:
                raise ValueError("Learned termination has an open gap")
        counts[
            {
                (2, 1): "newFoldThrough",
                (1, 2): "oldFoldThrough",
                (1, 1): "bothEnd",
                (2, 0): "onlyNewFold",
            }[tuple(m.sum(1))]
        ] += 1
    return dict(counts)


def compare(checked=True):
    verify()
    if checked and json.loads((OUT / "checked-seal.json").read_bytes()) != {
        k: old.sha(p) for k, p in acceptance.frozen().items()
    }:
        raise ValueError("Changed safeguarded drawings before scoring")
    extra = acceptance.extra()[1] if checked else []
    ref = references(extra)
    focus = json.loads(sources.bound(PARENT, "cohorts.json").read_bytes())["records"]
    ids = {(q["id"], q["mark"]): q["group"] for q in focus}
    native = json.loads(sources.bound(PARENT, "fieldwork.json").read_bytes())
    historical = next(
        q
        for q in focus
        if q["id"] == native["roofId"] and q["group"] == "long" and q["models"]["field"]["matched"]
    )
    cohort = []
    per = []
    detail = {}
    totals = {}
    edits = {}
    seen = set()
    registered = []
    rows = corpus.records(OUT / "drawings.jsonl")
    if checked:
        rows.extend(corpus.records(OUT / "checked-drawings.jsonl"))
    for r in rows:
        uid, arm, g = r["id"], r["arm"], r["g"]
        if (uid, arm) in seen:
            raise ValueError("Duplicate drawing for one roof and control")
        seen.add((uid, arm))
        role, marks, complete = ref[uid]
        targets = {
            k: [(np.asarray(q["points"]) * g).tolist() for q in marks if q["kind"] == k]
            for k in model.KINDS
        }
        neg = [(np.asarray(q["points"]) * g).tolist() for q in marks if q["kind"] == "none"]
        by_type, m = trial.ev.markscores(targets, r["lines"], g, complete, neg)
        # Match the signed benchmark's aggregation order before rounding metres.
        bucket = totals.setdefault(role, {}).setdefault(arm, [])
        bucket.extend(by_type.values())
        bucket.append({"markedNonfoldHits": m["markedNonfoldHits"]})
        per.append(dict(role=role, id=uid, arm=arm, complete=complete, edits=len(r["edits"]), **m))
        edits.setdefault(role, {}).setdefault(arm, Counter()).update(changes(r["edits"], g))
        if role == "human":
            annotated = judge.annotated(marks, r["lines"], g)
            for i, score in annotated.items():
                if (uid, i) in ids:
                    cohort.append(
                        dict(
                            id=uid,
                            mark=i,
                            group=ids[uid, i],
                            arm=arm,
                            kind=marks[i]["kind"],
                            **score,
                        )
                    )
            if uid == native["roofId"]:
                if native["sourceSha256"] != r["chip"]:
                    raise ValueError("Native reference has different pixels")
                i = historical["mark"]
                signed = annotated[i]
                p = np.array(historical["models"]["field"]["drawn"])
                action = next(
                    (
                        e
                        for e in r["edits"]
                        if e["proposal"]["kind"] == historical["kind"]
                        and np.allclose(e["proposal"]["points"], p, rtol=0, atol=0.002)
                    ),
                    None,
                )
                if action:
                    output = action["drawn"][0]
                    pp = np.array(output["points"])
                    if signed["matched"] and not np.allclose(
                        pp, signed["drawn"], rtol=0, atol=0.002
                    ):
                        # A different optical span can legitimately win the one-to-one assignment.
                        action = dict(action, matchedByAnotherLine=True)
                detail[arm] = dict(
                    humanMark=i,
                    target=marks[i]["points"].tolist(),
                    signed=signed,
                    drawnM=round(
                        float(np.linalg.norm(np.diff(np.asarray(signed["drawn"]), axis=0)) * g), 4
                    )
                    if signed["matched"]
                    else None,
                    nodeEdit=action,
                    roofEdits=len(r["edits"]),
                )
                registered.extend(
                    dict(arm=arm, id=native["lines"][j]["id"], **s)
                    for j, s in judge.annotated(native["lines"], r["lines"], g).items()
                )
    arms = {r["arm"] for r in rows}
    expected = {
        (uid, arm)
        for uid, (role, _, _) in ref.items()
        for arm in arms
        if role != "ch-additional" or arm in ("swiss", "vicmap", "vicmap-checked", "swiss-checked")
    }
    if seen != expected:
        raise ValueError("Missing evaluation drawings")
    scores = {k: {a: accumulated(v) for a, v in group.items()} for k, group in totals.items()}
    known = json.loads(sources.bound(PARENT, "scores.json").read_bytes())
    for role in ("human", "check", "ch-check"):
        for a, key in (("vicmap", "previous"), ("swiss", "swiss")):
            if scores[role][a] != known[role][key]:
                raise ValueError("Frozen scores differ from signed control")
    summaries = {}
    for group in ("long", "selector"):
        for arm in sorted(arms):
            hits = [q for q in cohort if q["group"] == group and q["arm"] == arm]
            summaries.setdefault(group, {})[arm] = dict(
                total=len(hits),
                matched=sum(q["matched"] for q in hits),
                coveredM=round(sum(q["coveredM"] for q in hits), 4),
                markedM=round(sum(q["markedM"] for q in hits), 4),
            )
    corpus.save(OUT / "scores.json", scores)
    corpus.save(OUT / "cohorts.json", dict(summary=summaries, records=cohort))
    corpus.save(
        OUT / "cambridge.json",
        dict(
            id=native["roofId"], fieldwork=native["url"], comparison=detail, nativeChecks=registered
        ),
    )
    corpus.save(OUT / "edit-counts.json", edits)
    with (OUT / "per-roof.csv").open("w") as f:
        cw = csv.DictWriter(f, fieldnames=per[0])
        cw.writeheader()
        cw.writerows(per)
    print("Local", scores["human"], flush=True)
    print("Long", summaries["long"], flush=True)


def probe(job):
    # Independent diagnostic for termination at survey junctions, separate from final drawing scores.
    r = job
    cv2.setNumThreads(1)
    im, roof, g = train.photo_roof("ch-survey-probe", r)
    frame = model.Photo(im, roof, g)
    marks = [q for q in r["internalLines"] if q["kind"] in model.KINDS]
    ps, cs, ks, ys, tags = fit.situations(
        im, frame, marks, g, True, np.random.default_rng(seed("terminal-test/" + r["id"]))
    )
    eligible = [
        i for i, y in enumerate(ys) if tags[i] == "survey junction" and min(y) >= 0 and sum(y) == 3
    ]
    stats = Counter()
    if not eligible:
        return {}
    x = frame.describe(
        [ps[i] for i in eligible], [cs[i] for i in eligible], [ks[i] for i in eligible]
    )
    for i, p in zip(eligible, model.probabilities(x, trial.weights()), strict=True):
        truth = int(np.argmin(ys[i]))
        short = int(np.argmin(np.linalg.norm(np.asarray(ps[i]).reshape(4, 2) - cs[i], axis=1)))
        end = int(np.argmin(p))
        stats.update(
            examples=1,
            learnedCorrectArm=int(end == truth),
            learnedCorrectAxis=int(end // 2 == truth // 2),
            shortestCorrectArm=int(short == truth),
            shortestCorrectAxis=int(short // 2 == truth // 2),
        )
    stats["roofs"] = 1
    return stats


def probe_survey():
    verify()
    held = [r for r in corpus.records(corpus.SURVEY / "test.jsonl") if sources.viable(r)]
    used = set(json.loads((OUT / "training.json").read_bytes())["roofIds"]) | set(
        trial.policy_card()["tuneIds"]
    )
    if used & {r["id"] for r in held}:
        raise ValueError("Trained on junction confirmation roofs")
    tally = Counter()
    with ProcessPoolExecutor(6) as pool:
        for v in pool.map(probe, held, chunksize=5):
            tally.update(v)
    corpus.save(OUT / "survey-arm-check.json", dict(screened=len(held), **dict(tally)))
    print("Surveyed T-junctions", dict(tally), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["primary", "final", "survey"], default="final")
    mode = parser.parse_args().mode
    if mode != "survey":
        compare(checked=mode == "final")
    else:
        probe_survey()

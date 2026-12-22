"""Revisit the 25 previously unavailable tips and two false parallel ridge additions."""

from collections import Counter
from functools import lru_cache

import numpy as np
from shapely.geometry import Point

from .. import natural_crest as geom
from . import evaluate_natural_crest as test

old, OUT, roofs = test.old, test.OUT, test.roofs


def directed_tip(p, u):
    return p[np.argmax(p @ u)]


def audit(directory=OUT, readback=test.frozen, tip_options=None):
    readback()
    frames = {r["id"]: (k, r) for k, r in test.cohorts()["previous-174"]}
    refs = roofs.parent.roofs.parent.judge.references(list(frames.values()))
    result = {r["id"]: r for r in old.corpus.records(directory / "drawings.jsonl")}
    old_audit = old.read(roofs.bound("unaltered-endpoint-audit.json"))
    raw = {}
    for name in ("fresh-baseline.jsonl", "natural-canopy-baseline.jsonl"):
        raw.update({r["id"]: r["raw"] for r in old.corpus.records(roofs.parent.WORK / name)})
    trials = []
    physical = {}
    reg = Counter()
    for flag in old_audit["shortTips"]:
        if flag["nearTreeM"] > 2.2 or flag["hasCorrectCandidate"]:
            continue
        uid = flag["id"]
        slot = flag["slot"]
        end = flag["end"]
        r = result[uid]
        k, row = frames[uid]
        im, shell, g = old.fit.field.photo_roof(k, row)
        frame = geom.Frame(im, shell, g)
        marks = refs[uid][1]
        seed = geom.base.path(raw[uid][slot]) * g
        u = seed[end] - seed[1 - end]
        u /= np.linalg.norm(u)
        target = old.trials.target_error(seed, end, marks, g)
        if target is None:
            raise ValueError("Unreplayed original independent reference")
        ridge_mark, mark_pt = min(
            ((i, j) for i, m in enumerate(marks) if m["kind"] == "ridge" for j in (0, 1)),
            key=lambda ij: np.linalg.norm(geom.base.path(marks[ij[0]])[ij[1]] * g - target),
        )
        eave = shell.boundary.distance(Point(target / g)) * g
        raw_survey = row.get("internalLines", [])
        if not raw_survey:
            # Clean predictor rows intentionally exclude these labels. Include steps only in this diagnosis.
            raw_survey = raw_marks()[uid]
        junction = min(
            (
                np.linalg.norm(geom.base.path(q) * g - target, axis=1).min()
                for q in raw_survey
                if q["kind"] != "ridge"
            ),
            default=np.inf,
        )
        stop = (
            "eave"
            if eave <= 0.5
            else "marked junction or step"
            if junction <= 0.5
            else "interior with no marked crossing"
        )
        before = geom.base.path(r["before"][slot]) * g
        destination = r["locations"][str(slot)]
        after = geom.base.path(r["after"][destination]) * g
        input_tip = directed_tip(before, u)
        output_tip = directed_tip(after, u)
        pool = frame.propose(r["before"], slot)[0]
        side = np.argmax(pool @ u, axis=1)
        closest = np.linalg.norm(pool[np.arange(len(pool)), side] - target, axis=1).min()
        if tip_options is not None:
            proposals = tip_options(frame, r["before"], slot, end)
            closest = (
                np.linalg.norm(proposals[0] - target, axis=1).min()
                if proposals is not None
                else np.linalg.norm(input_tip - target)
            )
        action = next(
            (
                e["action"]
                for e in r["edits"]
                if e["inputSlot"] == slot and e.get("end", end) == end
            ),
            "retained",
        )
        end_errors = {}
        for arm in ("before", "after"):
            mapping, _ = test.ridge_matches(r[arm], marks, g)
            s = next((i for i, m in mapping.items() if m == ridge_mark), None)
            best = (
                None
                if s is None
                else float(np.linalg.norm(directed_tip(geom.base.path(r[arm][s]) * g, u) - target))
            )
            end_errors[arm] = best
        physical[uid, ridge_mark, mark_pt] = end_errors
        rec = dict(
            id=uid,
            slot=slot,
            end=end,
            stop=stop,
            action=action,
            afterSlot=destination,
            referenceMark=ridge_mark,
            referenceEnd=mark_pt,
            targetPixels=(target / g).tolist(),
            beforeTipPixels=(input_tip / g).tolist(),
            afterTipPixels=(output_tip / g).tolist(),
            beforeErrorM=float(np.linalg.norm(input_tip - target)),
            afterErrorM=float(np.linalg.norm(output_tip - target)),
            nearestCandidateM=float(closest),
            beforeSignedBeyondM=float((input_tip - target) @ u),
            afterSignedBeyondM=float((output_tip - target) @ u),
        )
        trials.append(rec)
        reg["tips"] += 1
        reg["candidateWithinHalfM"] += int(closest <= 0.5)
        reg["beforeWithinHalfM"] += int(rec["beforeErrorM"] <= 0.5)
        reg["afterWithinHalfM"] += int(rec["afterErrorM"] <= 0.5)
        reg["afterWithinHalfMOnRetainedDrawing"] += int(
            action != "duplicate" and rec["afterErrorM"] <= 0.5
        )
        reg["afterWithinHalfMViaMergedLine"] += int(
            action == "duplicate" and rec["afterErrorM"] <= 0.5
        )
        for arm in ("before", "after"):
            reg[arm + "PastHalfM"] += int(rec[arm + "SignedBeyondM"] > 0.5)
    if len(trials) != 25:
        raise ValueError("Historical case identities changed")
    reg["distinctSurveyedEnds"] = len(physical)
    for arm in ("before", "after"):
        reg[arm + "MatchedDistinctWithinHalfM"] = sum(
            r[arm] is not None and r[arm] <= 0.5 for r in physical.values()
        )
    parallels = []
    for flag in old_audit["geometryChanges"]:
        uid = flag["id"]
        r = result[uid]
        g = r["g"]
        marks = refs[uid][1]
        slot = flag["slot"]
        newslot = r["locations"][str(slot)]
        arms = {}
        for arm, index in (("before", slot), ("after", newslot)):
            mapping, _ = test.ridge_matches(r[arm], marks, g)
            typed, _ = old.earlier.ends.moves.first.score(marks, True, r[arm], g)
            arms[arm] = dict(
                sourceSlot=index,
                matchedMark=mapping.get(index),
                points=r[arm][index]["points"],
                matchedLines={str(i): r[arm][i]["points"] for i in mapping},
                metrics=typed["ridge"],
            )
        action = next((e["action"] for e in r["edits"] if e["inputSlot"] == slot), "retained")
        parallels.append(
            dict(
                id=uid,
                previousExtraM=flag["addedM"],
                action=action,
                survey=[m["points"] for m in marks if m["kind"] == "ridge"],
                **arms,
            )
        )
    local = result["4fa078ff5ac6a8d4"]
    g = local["g"]
    oldslot = 8
    newslot = local["locations"][str(oldslot)]
    greenville = dict(
        id=local["id"], before=local["before"][oldslot], after=local["after"][newslot], scale=g
    )
    old.corpus.save(
        directory / "rechecks.json",
        dict(
            summary=dict(reg),
            stops=dict(Counter(r["stop"] for r in trials)),
            trials=trials,
            independentEnds=[
                dict(id=k[0], mark=k[1], end=k[2], **v) for k, v in sorted(physical.items())
            ],
            falseParallels=parallels,
            greenville=greenville,
        ),
    )
    print(dict(reg), [(p["action"], p["after"]["matchedMark"]) for p in parallels], flush=True)


@lru_cache(maxsize=1)
def raw_marks():
    return {
        r["id"]: r["internalLines"]
        for r in old.corpus.records(roofs.cases.corpus.SURVEY / "test.jsonl")
    }


if __name__ == "__main__":
    audit()

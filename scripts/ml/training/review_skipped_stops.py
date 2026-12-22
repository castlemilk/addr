"""Recheck every historical skipped tip against the final drawing and its selected candidate."""

import csv
from collections import Counter

import numpy as np

from . import evaluate_ridge_stop_choice as test

w, c, old, OUT = test.wing, test.model, test.old, test.OUT


def inspect(job, trial):
    _, role, row, b = job
    im, roof, g = old.fit.field.photo_roof(role, row)
    f = c.parent.Frame(im, roof, g)
    lines = b["lines"]
    slot, end = trial["outputSlot"], trial["end"]
    path = c.parent.geom.base.path(lines[slot]) * g
    t = np.array(trial["targetPixels"]) * g
    z = next(
        (
            z
            for i, e, z in c.options(
                f, lines, b["upstream"], b["edits"], {int(k): v for k, v in b["mapping"].items()}
            )
            if (i, e) == (slot, end)
        ),
        None,
    )
    if z is None:
        return dict(reason="upstream stop preserved")
    s = c.scores(z)
    h = w.hypothesis(f, lines, slot, end, z)
    j, r = (0, None) if h is None else (h[0], w.ratings(z, *h))
    i, v = w.decide(z, s, c.policy(), j, r, w.policy())
    witness = w.wall.ratings(w.wall.features(f, z))
    i, v, cert = w.corroborated(
        i, v, w.at_true_wall(w.corroboration(z, s, j, r), witness), w.agreement_policy()
    )
    fragments = (
        w.fragments.proposals(z, s, w.fragments.observations(f, lines, slot, z), witness)
        if not i
        else []
    )
    i, v, cert = w.choose_final(z, s, i, v, cert, r, witness, fragments, w.fragments.threshold())
    reason = "insufficient support for an extension"
    if i:
        ix, _, _ = w.hips.cap(
            z, s, i, v, cert, w.hips.crossing(lines, slot, end, g), w.hips.threshold()
        )
        evidence = w.owner.evidence(lines, f)
        bearing_index = w.bearing.along_ray(z, i, g, w.bearing.rule())
        if not ix:
            reason = "opposing folds meet first"
        elif not w.owner.keep(
            evidence, slot, z.advance[i], np.linalg.norm(path[1] - path[0]), w.owner.threshold()
        ):
            reason = "another parallel trace has stronger support"
        elif not bearing_index:
            reason = "eave would rotate the observed ridge"
        elif c.double_trace(
            lines,
            slot,
            z.points[[0, bearing_index]],
            z.points[bearing_index],
            g,
        ):
            reason = "another existing trace covers the extension"
        else:
            reason = (
                "different stop selected"
                if trial["after"]["errorM"] > 0.5
                and abs(trial["after"]["errorM"] - trial["before"]["errorM"]) > 0.01
                else "competing accepted trace covers the extension"
            )
    if trial["after"]["errorM"] <= 0.5:
        reason = "recovered in final drawing"
    err = np.linalg.norm(z.points - t, axis=1)
    k = int(np.argmin(err))
    _, local = c.alternatives(z, s)
    acceptable = err <= 0.5
    best = int(np.argmax(np.where(acceptable, local, -np.inf))) if acceptable.any() else k
    top = int(np.argmax(local))
    return dict(
        bestCorrectCandidateGain=float(local[best] - local[0]),
        localWinnerWithinHalfM=bool(err[top] <= 0.5),
        localWinnerErrorM=float(err[top]),
        localWinnerDistanceAdvancedM=float(z.advance[top]),
        correctCandidateAheadOfCurrent=bool(acceptable.any() and local[best] > local[0]),
        reason=reason,
        nearestCandidateM=float(err[k]),
        closestKind=int(z.kinds[k]),
        localStopScore=float(s["rank"][k]),
        localOverrunScore=float(s["risk"][k]),
        localPathSupport=float(s["path"][k]),
    )


def main():
    jobs = {q[2]["id"]: q for q in test.historical()[0]}
    pack = old.read(OUT / "recheck.json")
    rows = []
    for q in pack["trials"]:
        if q["originalCategory"] != "skipped":
            continue
        f = inspect(jobs[q["id"]], q)
        rows.append(
            dict(
                id=q["id"],
                line=q["outputSlot"],
                end=q["end"],
                type=q["kind"],
                mark=q["mark"],
                markEnd=q["markEnd"],
                beforeM=q["before"]["errorM"],
                afterM=q["after"]["errorM"],
                pastM=q["after"]["signedBeyondM"],
                **f,
            )
        )
    destination = OUT / "18-skipped-ends.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for q in rows for k in q)))
        writer.writeheader()
        writer.writerows(rows)
    old.corpus.save(
        OUT / "skipped-decisions.json",
        dict(
            reasons=Counter(q["reason"] for q in rows),
            candidateWithinHalfMetre=sum(q.get("nearestCandidateM", 100) < 0.5 for q in rows),
            stillSkippedAheadOfKeep=sum(
                q["afterM"] > 0.5 and q.get("correctCandidateAheadOfCurrent", False) for q in rows
            ),
            stillSkippedLocalWinnerCorrect=sum(
                q["afterM"] > 0.5 and q.get("localWinnerWithinHalfM", False) for q in rows
            ),
            rows=len(rows),
        ),
    )
    print("Skipped decisions", Counter(q["reason"] for q in rows), flush=True)


if __name__ == "__main__":
    main()

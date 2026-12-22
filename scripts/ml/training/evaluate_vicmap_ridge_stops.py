"""Score final native drawings once sealed. Audit the original 31 long lines individually."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import vicmap_junction_folds as graph
from .. import vicmap_ridge_stops as station
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import draw_vicmap_ridge_stops as draw
from . import evaluate_vicmap_fold_recovery as judge
from . import evaluate_vicmap_junction_ends as previous
from . import evaluate_vicmap_long_folds as metric
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .audit_vicmap_long_folds import measures
from .bench_roof_line_field import accumulated
from .fit_vicmap_ridge_stops import OUT, PARENT

ARMS = ("swiss", "vicmap", "vicmap-checked", "ridge-stops")


def projected(mark, predicted, g):
    t = np.array(mark, float)
    u = t[0] - t[1]
    u /= np.linalg.norm(u)
    v = u[::-1] * [-1, 1]
    p = np.asarray(predicted, float)
    p = p[np.argsort(-((p - t[1]) @ u))]
    d = (p - t) * g
    return dict(
        upperOverrunM=round(float(d[0] @ u), 4),
        upperAcrossM=round(float(d[0] @ v), 4),
        upperPointErrorM=round(float(np.linalg.norm(d[0])), 4),
        lowerOverrunM=round(float(-d[1] @ u), 4),
        lowerPointErrorM=round(float(np.linalg.norm(d[1])), 4),
        drawnM=round(float(np.linalg.norm(p[0] - p[1]) * g), 4),
        points=p.tolist(),
    )


def pool_matches(t, paths, g):
    paths = np.asarray(paths).reshape(-1, 2, 2)
    if not len(paths):
        return []
    a, d, s = measures(t, paths, g)
    screen = np.flatnonzero((a <= 10.00001) & (d <= 0.50001) & (s > 0.36))
    return [
        int(i) for i in screen if line_match_pairs([(t * g).tolist()], [(paths[i] * g).tolist()])
    ]


def diagnose(uid, mark, g):
    path = first.WORK / "additions/check" / (uid + ".npz")
    with np.load(path, allow_pickle=False) as arr:
        if len(arr["truth"]):
            raise ValueError("Supervised candidate bank in test")
        raw = arr["paths"][: int(arr["count"])]
    t = np.asarray(mark["points"])
    inputs = sources.load(uid)
    candidates = inputs["proposals"]
    raw_matches = pool_matches(t, raw, g)
    typed = pool_matches(t, [q["points"] for q in candidates], g)
    right = [i for i in typed if candidates[i]["kind"] == mark["kind"]]
    return dict(
        rawCandidates=len(raw_matches),
        shortlistMatches=len(typed),
        correctTypeShortlist=len(right),
        shortlisted=[
            dict(
                kind=candidates[i]["kind"],
                level=candidates[i]["level"],
                score=candidates[i]["score"],
                points=candidates[i]["points"],
                conflictsWithEarlierVicmap=[
                    q["kind"]
                    for q in inputs["vicmap"]
                    if graph.conflicts(np.array(candidates[i]["points"]), np.array(q["points"]), g)
                ],
            )
            for i in typed
        ],
        reason="correct type shortlisted"
        if right
        else "shortlist has another type"
        if typed
        else "raw candidate only"
        if raw_matches
        else "no matching raw candidate",
    )


def local_registration(uid, target, g):
    import cv2

    from . import mooroolbark_vicmap_trial as trial

    row = next(x for x in corpus.records(old.parent("corpus.jsonl")) if x["id"] == uid)
    ref = next(
        x for x in corpus.records(old.parent("held-out-human-marks.jsonl")) if x["id"] == uid
    )
    source = Path(ref["image"]["path"])
    if (
        old.sha(source) != row["frame"]
        or old.sha(corpus.WORK / "chips" / (uid + ".png")) != row["chipSha256"]
    ):
        raise ValueError("Incorrect source for camera check")
    scene = corpus.frame(row["scene"], row["sourceSignature"], row["frame"])
    basis = np.array([[0, 0], [120, 0], [0, 120]], np.float32)
    affine = cv2.getAffineTransform(
        basis, (corpus.world(basis, scene) - row["bounds"][:2]).astype("float32")
    )
    native = cv2.cvtColor(np.asarray(trial.image(row)), cv2.COLOR_RGB2GRAY)
    src = cv2.warpAffine(
        cv2.imread(str(source), cv2.IMREAD_GRAYSCALE), affine, (native.shape[1], native.shape[0])
    )

    def gradients(a):
        sm = cv2.GaussianBlur(a.astype("float32") / 255, (0, 0), 1.1)
        return np.dstack(
            [cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)]
        )

    native, src = gradients(native), gradients(src)
    x, y = np.rint(target[0]).astype(int)
    votes = []
    search = 16
    for radius in (14, 22, 32):
        template = src[y - radius : y + radius + 1, x - radius : x + radius + 1]
        region = native[
            y - radius - search : y + radius + search + 1,
            x - radius - search : x + radius + search + 1,
        ]
        m = cv2.matchTemplate(region, template, cv2.TM_CCORR_NORMED)
        r, c = np.unravel_index(m.argmax(), m.shape)
        votes.append(
            dict(
                windowPixels=2 * radius + 1,
                offsetPixels=[int(c - search), int(r - search)],
                score=round(float(m[r, c]), 3),
                zeroScore=round(float(m[search, search]), 3),
            )
        )
    reg = json.loads(sources.bound(sources.EARLIER, "capture-alignment.json").read_bytes())[
        "roofs"
    ][uid]
    delta = np.median([v["offsetPixels"] for v in votes], axis=0)
    return dict(
        chip=row["chipSha256"],
        gsd=g,
        localWindows=votes,
        localMedianOffsetM=(delta * g).round(3).tolist(),
        transferredUpperPoint=(target[0] + delta).round(2).tolist(),
        wholeRoofOffsetM=reg["offsetM"],
        wholeRoofFeatures=reg["featureCount"],
        wholeRoofPatchVotes=reg["agreeingPatches"],
        localScope="Overlapping review-only gradient windows. These estimates are contextual, not independent human endpoints. Official scores use the original signed points.",
    )


def save_csv(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run(overlap=False):
    from . import draw_vicmap_ridge_overlap as final

    arms = ARMS + (("overlap-stops",) if overlap else ())
    last = arms[-1]
    if draw.bound() != json.loads((OUT / "seal.json").read_bytes()):
        raise ValueError("Open or changed final prediction")
    _, _, _, fresh = draw.roster()
    if overlap and final.bound() != json.loads((OUT / "overlap-seal.json").read_bytes()):
        raise ValueError("Unsealed crease overlap trial")
    refs = previous.references(
        [*draw.previous.extra()[1], *fresh, *(final.fresh() if overlap else [])]
    )
    held = corpus.records(OUT / "drawings.jsonl")
    if overlap:
        held.extend(corpus.records(OUT / "overlap-drawings.jsonl"))
    historic = corpus.records(sources.bound(PARENT, "drawings.jsonl")) + corpus.records(
        sources.bound(PARENT, "checked-drawings.jsonl")
    )
    outputs = {(r["id"], r["arm"]): r for r in historic if r["arm"] in arms}
    for r in held:
        if (r["id"], r["arm"]) in outputs:
            raise ValueError("Duplicate control or final drawing")
        outputs[r["id"], r["arm"]] = r
    if set(outputs) != {(uid, a) for uid in refs for a in arms}:
        raise ValueError("Missing comparisons")
    baseline = json.loads(sources.bound(PARENT, "cohorts.json").read_bytes())
    long = {
        (r["id"], r["mark"]): r
        for r in baseline["records"]
        if r["group"] == "long" and r["arm"] == "vicmap-checked"
    }
    (focus,) = [p for p, q in long.items() if q["matched"]]
    if (
        len(long) != 31
        or focus[0] != json.loads(sources.bound(PARENT, "cambridge.json").read_bytes())["id"]
    ):
        raise ValueError("Focus group changed")
    totals = defaultdict(lambda: defaultdict(list))
    cases = {}
    per = []
    detail = {}
    shifts = defaultdict(Counter)
    for (uid, a), r in outputs.items():
        role, marks, complete = refs[uid]
        if r["role"] != role:
            raise ValueError("Wrong reference group")
        g = r["g"]
        truth = {
            k: [(np.asarray(v["points"]) * g).tolist() for v in marks if v["kind"] == k]
            for k in station.KINDS
        }
        neg = [(np.asarray(v["points"]) * g).tolist() for v in marks if v["kind"] == "none"]
        by, score = metric.markscores(truth, r["lines"], g, complete, neg)
        totals[role][a].extend([*by.values(), {"markedNonfoldHits": score["markedNonfoldHits"]}])
        if a == last:
            shifts[role].update(
                dict(
                    movedTips=len(r["edits"]),
                    added=len(r["added"]),
                    changedRoofs=int(bool(r["edits"] or r["added"])),
                )
            )
        per.append(dict(role=role, id=uid, arm=a, complete=complete, **score))
        if role != "human":
            continue
        ann = judge.annotated(marks, r["lines"], g)
        for i, v in ann.items():
            if (uid, i) not in long:
                continue
            if (uid, i) not in cases:
                cases[uid, i] = dict(
                    id=uid,
                    mark=i,
                    kind=marks[i]["kind"],
                    markedM=v["markedM"],
                    candidate=diagnose(uid, marks[i], g),
                    models={},
                )
            cases[uid, i]["models"][a] = v
            if (uid, i) == focus:
                target = np.array(marks[i]["points"])
                ends = projected(target, v["drawn"], g) if v["matched"] else None
                detail[a] = dict(match=v, endpoint=ends, g=g)
                if a == last:
                    close = [
                        (j, m)
                        for j, m in enumerate(marks)
                        if j != i
                        and m["kind"] == "ridge"
                        and np.linalg.norm(np.asarray(m["points"]) - target[0], axis=1).min() * g
                        < 0.1
                    ]
                    detail["native"] = local_registration(uid, target, g)
                    detail["mark"] = target.tolist()
                    detail["adjacentRidges"] = [
                        dict(
                            mark=j,
                            points=np.asarray(m["points"]).tolist(),
                            matched=ann[j]["matched"],
                        )
                        for j, m in close
                    ]
    photo_point = np.array(detail["native"]["transferredUpperPoint"])
    detail["native"]["distanceToPhotoTransferredEstimateM"] = {
        arm: round(
            float(
                np.linalg.norm(np.array(detail[arm]["endpoint"]["points"][0]) - photo_point)
                * detail[arm]["g"]
            ),
            4,
        )
        for arm in arms
        if detail[arm]["endpoint"] is not None
    }
    scores = {k: {a: accumulated(v) for a, v in d.items()} for k, d in totals.items()}
    archived = json.loads(sources.bound(PARENT, "scores.json").read_bytes())
    for k in scores.keys() - {"ch-stop-fresh", "ch-overlap-fresh"}:
        for a in ("swiss", "vicmap", "vicmap-checked"):
            if scores[k][a] != archived[k][a]:
                raise ValueError(f"Historic score mismatch for {k}, {a}")
    scores["prior128"] = {
        a: accumulated([scores[k][a] for k in ("ch-fresh", "ch-additional")]) for a in arms
    }
    cohort = {}
    for tag, selected in [
        ("all31", cases),
        ("remaining30", {p: q for p, q in cases.items() if p != focus}),
    ]:
        cohort[tag] = {}
        for a in arms:
            rows = [q["models"][a] for q in selected.values()]
            cohort[tag][a] = dict(
                missed=sum(not v["matched"] for v in rows),
                marked=len(rows),
                coveredM=round(sum(q["coveredM"] for q in rows), 4),
                markedM=round(sum(q["markedM"] for q in rows), 4),
            )
    summary = Counter(
        q["candidate"]["reason"]
        for p, q in cases.items()
        if p != focus and not q["models"][last]["matched"]
    )
    corpus.save(OUT / "scores.json", scores)
    corpus.save(
        OUT / "long-lines.json",
        dict(
            focus=dict(id=focus[0], mark=focus[1]),
            cohorts=cohort,
            remainingMissReasons=summary,
            records=list(cases.values()),
        ),
    )
    corpus.save(OUT / "cambridge.json", dict(id=focus[0], index=focus[1], **detail))
    corpus.save(OUT / "changes.json", shifts)
    save_csv(OUT / "per-roof.csv", per)
    print(
        "Focus",
        detail[last]["endpoint"],
        "long",
        cohort["remaining30"][last],
        "misses",
        dict(summary),
        flush=True,
    )
    print("Native", detail["native"]["localWindows"], flush=True)


if __name__ == "__main__":
    import sys

    run("--overlap" in sys.argv)

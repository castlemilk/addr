"""Freeze roof-line predictions before checking independent local edits and surveyed roofs."""

import argparse
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .. import review_drainage_steps as runs
from .. import roof_drainage_seams as seams
from .. import roof_line_field as model
from ..query_small_eaves import missing_paths
from ..roof_skeleton_events import bounded_solver
from . import drainage_roof_samples as aerial
from .prepare_roof_crests import surveyed_crests
from .roof_line_field_data import FRESH, OUT, SOURCES, WORK
from .score_drainage_seams import eave
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure

LOCAL = Path(".run/shadow-valleys/mooroolbark-after.json")
SHADOW = Path("docs/mooroolbark-residential/raised-step-valleys/shadow-valleys")


def jobs(groups):
    return [(s, r) for s in groups for r in read(aerial.WORK / s / "inputs.json")]


def parallel(fn, tasks):
    with ProcessPoolExecutor(max_workers=7) as pool:
        return list(pool.map(fn, tasks, chunksize=1))


def baseline(job):
    group, r = job
    cv2.setNumThreads(1)
    uid, g = r["id"], r["g"]
    folder = aerial.WORK / group
    f = folder / "graphs" / (uid + ".json")
    if not f.exists():
        aerial.draw((folder, r, False))
    base = read(f)
    im, views = aerial.photographs(folder, r)
    roof = eave(base)
    cached = folder / "scores" / (uid + ".json")
    with bounded_solver():
        evidence = (
            read(cached)
            if cached.is_file()
            else seams.score(*seams.features(im, roof, 2 * g, base["graph"], views=views, factor=2))
        )
        graph = runs.resolve(base["graph"], roof, 2 * g, evidence, seams.registered()[1]["policy"])
        extra = missing_paths(im, roof, 2 * g, graph, views, 2, (0, 0), ranked=True, guarded=True)

    def native(lines):
        return [
            dict(kind=q.get("kind", "valley"), points=(np.array(q["points"]) * 2).tolist())
            for q in lines
        ]

    path = WORK / "before" / group / (uid + ".json")
    write(
        path,
        dict(
            lines=native(graph["lines"]),
            review=native(extra["missingValleyPaths"]),
            eave=digest(f),
            photo=r["photo"],
        ),
    )
    return uid, digest(path)


def before(groups):
    for group in groups:
        rows = jobs([group])
        paths = [(WORK / "before" / group / (r["id"] + ".json")) for _, r in rows]
        parallel(
            baseline, [job for job, path in zip(rows, paths, strict=True) if not path.exists()]
        )
        write(OUT / (group + "-before.json"), {p.stem: digest(p) for p in paths})
        print(group, len(paths), flush=True)


@lru_cache(maxsize=1)
def trial_session():
    path = WORK / "field.onnx"
    return model._session(path, digest(path))


def pool_for(job):
    group, r = job
    folder = aerial.WORK / group
    cv2.setNumThreads(1)
    im, _ = aerial.photographs(folder, r)
    b = read(folder / "graphs" / (r["id"] + ".json"))
    prior = read(WORK / "before" / group / (r["id"] + ".json"))["lines"]
    xy, x = model.observation(trial_session(), im, shell(b), r["g"], prior)
    file = WORK / "selector.npz"
    return r["id"], model.ranked(xy, x, model.segment_heads(file, digest(file)))


@lru_cache(maxsize=5)
def mesh(tile):
    confirmation = OUT / "confirmation-sources.json"
    src = {
        **read(SOURCES),
        **read(OUT / "fresh-sources.json"),
        **(read(confirmation) if confirmation.exists() else {}),
    }[tile]
    folder = Path(src["folder"])
    file = folder / (tile + ".roofs.json")
    receipt = read(folder / "survey-partitions.json")
    assert (
        receipt["source"] == src["survey"]["sha256"] and digest(file) == receipt["partitions"][tile]
    )
    return dict(read(file))


def truth(row, ans):
    g = row["g"]
    ref = surveyed_crests(np.asarray(mesh(row["tile"])[row["id"]]))

    def points(lines):
        return (
            np.asarray(lines).reshape(-1, 2, 2) * [1, -1] + np.asarray(ans["pixelOrigin"]) * g
        ).tolist()

    return dict(
        ridge=points(ref["ridge"]),
        hip=points(ref["hip"]),
        valley=(np.array(ans["valleys"]) * g).tolist(),
    )


def scored(ref, lines, g):
    out = {}
    for k in model.KINDS:
        p = [(np.array(line["points"]) * g).tolist() for line in lines if line["kind"] == k]
        m = measure(ref[k], p)
        out[k] = dict(
            marked=m["marked"],
            drawn=m["drawn"],
            missed=m["marked"] - len(m["matches"]),
            false=m["drawn"] - len(m["matches"]),
            matched=len(m["matches"]),
            full=len(m["whole"]),
            markedM=m["markedM"],
            coveredM=m["coveredM"],
            unsupportedM=m["unsupportedM"],
        )
    return out


def accumulated(items):
    c = Counter()
    for r in items:
        c.update(r)
    return {k: round(v, 4) for k, v in c.items()}


def calibrate():
    from ..experiments.roof_benchmark.reviews import line_match_pairs

    examples = jobs(["calibrate"])
    pools = dict(parallel(pool_for, examples))
    answers = read(aerial.WORK / "calibrate/answers.json")
    thresholds = np.array(
        [
            0.15,
            0.25,
            0.35,
            0.45,
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
            0.73,
            0.76,
            0.79,
            0.82,
            0.85,
            0.88,
            0.90,
            0.92,
            0.94,
            0.96,
            0.97,
            0.98,
            0.99,
        ]
    )
    totals = {k: np.zeros((len(thresholds), 3), int) for k in model.KINDS}
    incumbent = {k: np.zeros(2, int) for k in model.KINDS}
    for _, row in examples:
        uid, g = row["id"], row["g"]
        ref = truth(row, answers[uid])
        base = read(WORK / "before/calibrate" / (uid + ".json"))["lines"]
        for k in model.KINDS:
            prediction = [
                (np.asarray(line["points"]) * g).tolist() for line in base if line["kind"] == k
            ]
            incumbent[k] += [len(line_match_pairs(ref[k], prediction)), len(prediction)]
            ordered = model.select(
                [r for r in pools[uid] if r["kind"] == k], {k: thresholds[0]}, g, prior=base
            )
            for i, t in enumerate(thresholds):
                guesses = [(np.array(r["points"]) * g).tolist() for r in ordered if r["score"] >= t]
                totals[k][i] += [
                    len(line_match_pairs(ref[k], prediction + guesses)),
                    len(prediction) + len(guesses),
                    len(ref[k]),
                ]
    chosen = {}
    for k in model.KINDS:
        tp, draw, n = totals[k].T
        floor = incumbent[k][0] / max(1, incumbent[k][1])
        precision = tp / np.maximum(draw, 1)
        f1 = 2 * tp / np.maximum(n + draw, 1)
        # Maximise count F1 at or above incumbent precision whenever attainable.
        allowed = (precision >= floor) & (tp > incumbent[k][0])
        best = int(np.argmax(np.where(allowed, f1, -1) if allowed.any() else f1))
        chosen[k] = float(thresholds[best])
    write(
        OUT / "calibration.json",
        dict(
            n=len(examples),
            grid=thresholds.tolist(),
            counts={k: v.tolist() for k, v in totals.items()},
            incumbent={k: v.tolist() for k, v in incumbent.items()},
            thresholds=chosen,
        ),
    )
    dst = model.CARD.with_suffix(".onnx")
    shutil.copyfile(WORK / "field.onnx", dst)
    selector = model.CARD.with_suffix(".npz")
    shutil.copyfile(WORK / "selector.npz", selector)
    write(
        model.CARD,
        dict(
            version=model.VERSION,
            weights=digest(dst),
            selector=digest(selector),
            selectorTraining=digest(OUT / "selector-training.json"),
            engine=digest(Path(model.__file__)),
            thresholds=chosen,
            training=digest(OUT / "training.json"),
            calibration=digest(OUT / "calibration.json"),
            inputs=["RGB", "eave with holes", "previous automatic lines"],
            roles=model.KINDS,
        ),
    )
    print("Frozen", chosen, flush=True)


def drawing(job):
    group, r = job
    cv2.setNumThreads(1)
    folder = aerial.WORK / group
    path = folder / "graphs" / (r["id"] + ".json")
    b = read(path)
    im, _ = aerial.photographs(folder, r)
    prior = read(WORK / "before" / group / (r["id"] + ".json"))["lines"]
    pool = []
    added = model.additions(im, shell(b), r["g"], prior, audit=pool)
    write(WORK / "candidates" / group / (r["id"] + ".json"), pool)
    return r["id"], dict(
        lines=[*prior, *added],
        added=len(added),
        pool=digest(WORK / "candidates" / group / (r["id"] + ".json")),
        eave=digest(path),
        photo=r["photo"],
    )


def draw(groups):
    for group in groups:
        result = dict(parallel(drawing, jobs([group])))
        path = WORK / (group + "-after.json")
        write(path, result)
        write(
            OUT / (group + "-after.json"),
            dict(buildings=len(result), predictions=digest(path), model=digest(model.CARD)),
        )
        print(group, "frozen", len(result), flush=True)


def missed_valleys(ref, lines, pool, g, threshold):
    from ..experiments.roof_benchmark.reviews import line_match_pairs

    predicted = [(np.array(q["points"]) * g).tolist() for q in lines if q["kind"] == "valley"]
    found = {i for i, _ in line_match_pairs(ref, predicted)}
    counts = Counter()
    q = np.array([line["points"] for line in pool]).reshape(-1, 2, 2) * g
    lengths = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
    for i, points in enumerate(ref):
        if i in found:
            continue
        a, b = np.array(points)
        length = np.linalg.norm(b - a)
        v = (b - a) / length
        good = np.flatnonzero(
            (np.abs((q[:, 1] - q[:, 0]) @ v) >= lengths * np.cos(np.deg2rad(10)))
            & (lengths >= length * 0.49)
            & (lengths <= length / 0.49)
            & (np.linalg.norm(q.mean(1) - (a + b) / 2, axis=1) < (lengths + length) * 0.5 + 0.5)
        )
        close = [pool[j] for j in good if line_match_pairs([points], [q[j].tolist()])]
        role = [item for item in close if item["kind"] == "valley"]
        reason = (
            "no matching candidate"
            if not close
            else "another role"
            if not role
            else "under threshold"
            if max(item["score"] for item in role) < threshold
            else "geometry conflict or competing match"
        )
        counts[reason] += 1
    return dict(counts)


def grade(groups):
    all_rows = []
    for group in groups:
        folder = aerial.WORK / group
        final = WORK / (group + "-after.json")
        seal = read(OUT / (group + "-after.json"))
        assert seal == dict(
            buildings=len(read(folder / "inputs.json")),
            predictions=digest(final),
            model=digest(model.CARD),
        )
        before_seal = read(OUT / (group + "-before.json"))
        after, answers = read(final), read(folder / "answers.json")
        fit_ids = set()
        for tile in read(OUT / "training-sources.json"):
            fit_ids.update(r["id"] for r in read(WORK / (tile + ".json")))
        assert not fit_ids.intersection(after)
        for r in read(folder / "inputs.json"):
            uid, g = r["id"], r["g"]
            f = WORK / "before" / group / (uid + ".json")
            assert digest(f) == before_seal[uid]
            b = read(f)
            assert (
                b["eave"] == after[uid]["eave"] and b["photo"] == after[uid]["photo"] == r["photo"]
            )
            ref = truth(r, answers[uid])
            trace = WORK / "candidates" / group / (uid + ".json")
            assert after[uid]["pool"] == digest(trace)
            gaps = missed_valleys(
                ref["valley"],
                after[uid]["lines"],
                read(trace),
                g,
                read(model.CARD)["thresholds"]["valley"],
            )
            from ..shadow_valleys import low_light

            photo, _ = aerial.photographs(folder, r)
            dark = low_light(photo, shell(read(folder / "graphs" / (uid + ".json"))), g)
            all_rows.append(
                dict(
                    group=group,
                    id=uid,
                    morphology=answers[uid]["group"],
                    darkShare=dark,
                    remainingValleys=gaps,
                    before=scored(ref, b["lines"], g),
                    beforeWithReview=scored(ref, b["lines"] + b["review"], g),
                    reviewCount=len(b["review"]),
                    after=scored(ref, after[uid]["lines"], g),
                )
            )

    def summary(rows):
        return {
            s: {k: accumulated(r[s][k] for r in rows) for k in model.KINDS}
            for s in ("before", "beforeWithReview", "after")
        }

    report = dict(
        roofs=len(all_rows),
        total=summary(all_rows),
        individualReviewSuggestions=sum(r["reviewCount"] for r in all_rows),
        remainingValleys=accumulated(r["remainingValleys"] for r in all_rows),
        naturallyDark=dict(
            roofs=sum(r["darkShare"] >= 0.14 for r in all_rows),
            scores=summary([r for r in all_rows if r["darkShare"] >= 0.14]),
        ),
        byArea={group: summary([r for r in all_rows if r["group"] == group]) for group in groups},
        byShape={
            group: summary([r for r in all_rows if r["morphology"] == group])
            for group in ("valley", "step", "control")
        },
    )
    write(OUT / "survey-results.json", report)
    write(WORK / "survey-cases.json", all_rows)
    print(report["total"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("before", "calibrate", "draw", "grade"))
    cli.add_argument("groups", nargs="*")
    args = cli.parse_args()
    if args.action == "calibrate":
        calibrate()
    else:
        {"before": before, "draw": draw, "grade": grade}[args.action](args.groups or FRESH)

    if sys.platform == "darwin":
        sys.stdout.flush()
        os._exit(0)

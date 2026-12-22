"""Freeze pitch-junction drawings and compare to independently registered survey spans."""

import argparse
import shutil
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .. import pitch_junction_evidence as verification
from .. import pitch_junction_spans as model
from .. import roof_line_field as field
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .pitch_junction_data import OUT, WORK
from .prepare_roof_crests import surveyed_crests
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write


def fresh():
    return [s["split"] for s in read(OUT / "fresh-sources.json").values()]


def enroll():
    for tile, spec in read(OUT / "fresh-sources.json").items():
        group = spec["split"]
        aerial.QUOTAS[group] = (40, 22, 18)
        rows, answers = aerial.sample(tile, spec)
        folder = aerial.WORK / group
        write(folder / "inputs.json", rows)
        write(folder / "answers.json", answers)
        write(
            OUT / (group + "-enrolled.json"),
            dict(
                ids=[r["id"] for r in rows],
                inputs=digest(folder / "inputs.json"),
                answers=digest(folder / "answers.json"),
            ),
        )
    for group in [*fresh(), "fit", "rankfit"]:
        tasks = bench.jobs([group])
        paths = [bench.WORK / "before" / group / (row["id"] + ".json") for _, row in tasks]
        bench.parallel(
            bench.baseline,
            [job for path, job in zip(paths, tasks, strict=True) if not path.exists()],
        )
        if group in fresh():
            write(OUT / (group + "-base.json"), {p.stem: digest(p) for p in paths})


def wide_baseline(job):
    group, row = job
    uid = row["id"]
    folder = aerial.WORK / group
    base = bench.WORK / "before" / group / (uid + ".json")
    eave = folder / "graphs" / (uid + ".json")
    prior = read(base)
    assert digest(eave) == prior["eave"] and row["photo"] == prior["photo"]
    im, _ = aerial.photographs(folder, row)
    wider = field.additions(im, shell(read(eave)), row["g"], prior["lines"])
    return uid, dict(
        lines=prior["lines"] + wider, source=row["photo"], eave=digest(eave), base=digest(base)
    )


def freeze_wider():
    for group in ["calibrate", *fresh()]:
        out = WORK / (group + "-wide.json")
        write(out, dict(bench.parallel(wide_baseline, bench.jobs([group]))))
        write(
            OUT / (group + "-wide-seal.json"),
            dict(
                model=digest(field.CARD),
                predictions=digest(out),
                inputs=digest(aerial.WORK / group / "inputs.json"),
            ),
        )


@lru_cache(maxsize=8)
def wider(group):
    if group in bench.FRESH:
        folder, report = bench.WORK, bench.OUT
        path = folder / (group + "-after.json")
        manifest = read(report / (group + "-after.json"))
    else:
        path = WORK / (group + "-wide.json")
        manifest = read(OUT / (group + "-wide-seal.json"))
    assert digest(path) == manifest["predictions"] and manifest["model"] == digest(field.CARD)
    return read(path)


@lru_cache(maxsize=1)
def trial():
    session = field._session(WORK / "endpoint.onnx", read(OUT / "training.json")["weights"])
    heads = field.segment_heads(
        WORK / "selector.npz", read(OUT / "selector-training.json")["weights"]
    )
    return session, heads


def capture(job):
    group, r = job
    cv2.setNumThreads(1)
    uid = r["id"]
    folder = aerial.WORK / group
    graph = folder / "graphs" / (uid + ".json")
    wide = wider(group)[uid]
    assert r["photo"] == wide.get("source", wide.get("photo")) and digest(graph) == wide["eave"]
    photo, _ = aerial.photographs(folder, r)
    opts = model.pool(*trial(), photo, shell(read(graph)), r["g"])
    file = WORK / "candidates" / group / (uid + ".json")
    write(file, opts)
    return uid, digest(file)


def capture_group(group):
    tasks = bench.jobs([group])
    return dict(bench.parallel(capture, tasks))


def metric_lines(lines, role, g):
    return [(np.asarray(line["points"]) * g).tolist() for line in lines if line["kind"] == role]


def calibrate():
    group = "calibrate"
    seals = capture_group(group)
    write(OUT / "calibration-pools.json", seals)
    tasks = bench.jobs([group])
    answers = read(aerial.WORK / group / "answers.json")
    levels = [
        0.40,
        0.55,
        0.65,
        0.72,
        0.78,
        0.82,
        0.86,
        0.89,
        0.91,
        0.93,
        0.945,
        0.96,
        0.97,
        0.98,
        0.985,
        0.99,
        0.995,
        1.000001,
    ]
    counts = {k: np.zeros((len(levels), 3), int) for k in model.ROLES}
    for _, r in tasks:
        uid, g = r["id"], r["g"]
        ref = bench.truth(r, answers[uid])
        pool = read(WORK / "candidates" / group / (uid + ".json"))
        base = wider(group)[uid]["lines"]
        for k in model.ROLES:
            prev = metric_lines(base, k, g)
            before = len(line_match_pairs(ref[k], prev))
            ordered = field.select(
                [q for q in pool if q["kind"] == k], {k: levels[0]}, g, prior=base
            )
            for i, t in enumerate(levels):
                more = metric_lines([q for q in ordered if q["score"] >= t], k, g)
                added = len(line_match_pairs(ref[k], prev + more)) - before
                counts[k][i] += [added, len(more) - added, int(added > 0)]
    chosen = {}
    for k in model.ROLES:
        hit, fp, roofs = counts[k].T
        # Require at least as many recovered marks as new false lines on development calibration.
        # Ties favour the stricter operating point. A role can abstain if unsupported.
        utility = np.where((hit >= fp) & (roofs >= 3), hit - 0.8 * fp, -1.0)
        utility[-1] = 0
        chosen[k] = levels[len(levels) - 1 - int(np.argmax(utility[::-1]))]
    write(
        OUT / "calibration.json",
        dict(
            roofs=len(tasks),
            levels=levels,
            counts={k: q.tolist() for k, q in counts.items()},
            thresholds=chosen,
        ),
    )
    shutil.copyfile(WORK / "endpoint.onnx", model.CARD.with_suffix(".onnx"))
    shutil.copyfile(WORK / "selector.npz", model.CARD.with_suffix(".npz"))
    write(
        model.CARD,
        dict(
            version=model.VERSION,
            parent=digest(field.CARD),
            weights=digest(WORK / "endpoint.onnx"),
            selector=digest(WORK / "selector.npz"),
            engine=digest(Path(model.__file__)),
            thresholds=chosen,
            training=digest(OUT / "training.json"),
            selectorTraining=digest(OUT / "selector-training.json"),
            calibration=digest(OUT / "calibration.json"),
            inputs=[
                "registered RGB",
                "eave including holes",
                "previous automatic lines for duplicate and crossing checks",
            ],
        ),
    )
    print(counts, chosen, flush=True)


def draw(groups):
    all_ids = set()
    known = set()
    for tile in read(OUT / "development.json"):
        known.update(r["id"] for r in read(bench.WORK / (tile + ".json")))
    known.update(r["id"] for _, r in bench.jobs(["calibrate"]))
    old_ids = set()
    for group in (*bench.FRESH, "line-basel-confirm", "line-baden-confirm", "line-uster-confirm"):
        old_ids.update(r["id"] for _, r in bench.jobs([group]))
    for group in groups:
        tasks = bench.jobs([group])
        ids = {r["id"] for _, r in tasks}
        assert not ids.intersection(known | all_ids) and len(ids) == len(tasks)
        if group in fresh():
            assert not ids.intersection(old_ids)
        all_ids.update(ids)
        seals = capture_group(group)
        thresholds = model.registered()[2]["thresholds"]
        rows = {}
        for _, r in tasks:
            uid = r["id"]
            base = wider(group)[uid]
            pool = read(WORK / "candidates" / group / (uid + ".json"))
            extra = field.select(pool, thresholds, r["g"], prior=base["lines"])
            rows[uid] = dict(
                lines=base["lines"] + extra, pool=seals[uid], photo=r["photo"], eave=base["eave"]
            )
        path = WORK / (group + "-after.json")
        write(path, rows)
        write(
            OUT / (group + "-predictions.json"),
            dict(
                count=len(rows),
                inputs=digest(aerial.WORK / group / "inputs.json"),
                predictions=digest(path),
                model=digest(model.CARD),
            ),
        )
        print("Frozen", group, len(rows), flush=True)


@lru_cache(maxsize=3)
def fresh_mesh(tile):
    spec = read(OUT / "fresh-sources.json")[tile]
    folder = Path(spec["folder"])
    receipt = read(folder / "survey-partitions.json")
    file = folder / (tile + ".roofs.json")
    assert receipt["source"] == spec["survey"]["sha256"] and receipt["partitions"][tile] == digest(
        file
    )
    return dict(read(file))


def refs(group, row, ans):
    if group not in fresh():
        return bench.truth(row, ans)
    g = row["g"]
    tri = np.asarray(fresh_mesh(row["tile"])[row["id"]])
    crests = surveyed_crests(tri)
    truth = {
        k: (np.asarray(v).reshape(-1, 2, 2) * [1, -1] + np.asarray(ans["pixelOrigin"]) * g).tolist()
        for k, v in crests.items()
        if k in ("hip", "ridge")
    }
    truth["valley"] = (np.asarray(ans["valleys"]) * g).tolist()
    return truth


def near(points, pool, g):
    q = np.asarray([line["points"] for line in pool]).reshape(-1, 2, 2) * g
    delta = q[:, 1] - q[:, 0]
    sizes = np.linalg.norm(delta, axis=1)
    a, b = np.asarray(points)
    length = np.linalg.norm(b - a)
    u = (b - a) / length
    possible = (
        (np.abs(delta @ u) >= sizes * np.cos(np.deg2rad(10)))
        & (sizes >= length * 0.49)
        & (sizes <= length / 0.49)
        & (np.linalg.norm(q.mean(1) - (a + b) / 2, axis=1) < (sizes + length) * 0.5 + 0.5)
    )
    return [j for j in np.flatnonzero(possible) if line_match_pairs([points], [q[j].tolist()])]


def tally(items):
    return {
        s: {k: bench.accumulated(r[s][k] for r in items) for k in field.KINDS}
        for s in ("before", "after")
    }


def grade(groups, name, *, verified=False):
    card = verification.CARD if verified else model.CARD
    level = (
        read(card)["policy"]["valley"]["add"] if verified else read(card)["thresholds"]["valley"]
    )
    wing_floor = read(card).get("wingFloor", 1.000001)
    pooldir = "verified-candidates" if verified else "candidates"
    rows = []
    reasons = Counter()
    closures = []
    for group in groups:
        folder = aerial.WORK / group
        answers = read(folder / "answers.json")
        seal = read(OUT / (group + ("-verified-seal.json" if verified else "-predictions.json")))
        final = WORK / (group + ("-verified.json" if verified else "-after.json"))
        assert (
            digest(final) == seal["predictions"]
            and seal["model"] == digest(card)
            and digest(folder / "inputs.json") == seal["inputs"]
        )
        if group in fresh():
            assert (
                digest(folder / "answers.json") == read(OUT / (group + "-enrolled.json"))["answers"]
            )
        after = read(final)
        for r in read(folder / "inputs.json"):
            uid, g = r["id"], r["g"]
            ref = refs(group, r, answers[uid])
            b = wider(group)[uid]
            a = after[uid]
            path = WORK / pooldir / group / (uid + ".json")
            assert digest(path) == a["pool"] and a["eave"] == b["eave"] and a["photo"] == r["photo"]
            oldscore = bench.scored(ref, b["lines"], g)
            newscore = bench.scored(ref, a["lines"], g)
            rows.append(
                dict(
                    id=uid,
                    group=group,
                    shape=answers[uid]["group"],
                    before=oldscore,
                    after=newscore,
                    reviewCount=len(a.get("review", [])),
                    withReview=bench.scored(ref, a["lines"] + a["review"], g)
                    if a.get("review")
                    else newscore,
                )
            )
            if group not in bench.FRESH:
                continue
            source = bench.WORK / "candidates" / group / (uid + ".json")
            assert b["pool"] == digest(source)
            oldpool, pool = read(source), read(path)
            marked = ref["valley"]
            matched = {
                i for i, _ in line_match_pairs(marked, metric_lines(b["lines"], "valley", g))
            }
            pairs = dict(line_match_pairs(marked, metric_lines(a["lines"], "valley", g)))
            for i, line in enumerate(marked):
                if i in matched:
                    continue
                if near(line, oldpool, g):
                    continue
                hits = near(line, pool, g)
                typed = [j for j in hits if pool[j]["kind"] == "valley"]
                review_matches = dict(
                    line_match_pairs(
                        marked, metric_lines(a["lines"] + a.get("review", []), "valley", g)
                    )
                )
                reasons["original"] += 1
                reasons["nowHasGeometry"] += bool(hits)
                reasons["nowValleyCandidate"] += bool(typed)
                reasons["overThreshold"] += any(
                    pool[j]["score"] >= (wing_floor if pool[j]["family"] == 7 else level)
                    for j in typed
                )
                reasons["drawn"] += i in pairs
                reasons["withReview"] += i in review_matches
                closures.append(
                    dict(
                        group=group,
                        id=uid,
                        mark=i,
                        hasGeometry=bool(hits),
                        valleyCandidate=bool(typed),
                        drawn=i in pairs,
                    )
                )
    report = dict(
        roofs=len(rows),
        total=tally(rows),
        byShape={
            k: tally([r for r in rows if r["shape"] == k]) for k in ("valley", "step", "control")
        },
        byArea={g: tally([r for r in rows if r["group"] == g]) for g in groups},
    )
    report["reviewCount"] = sum(r["reviewCount"] for r in rows)
    report["withReview"] = {
        k: bench.accumulated(r["withReview"][k] for r in rows) for k in field.KINDS
    }
    if closures:
        assert reasons["original"] == 85
        report["originalNoCandidate"] = dict(reasons)
        write(OUT / ("verified-original-85.json" if verified else "original-85.json"), closures)
    write(OUT / (name + "-results.json"), report)
    write(WORK / (name + "-scores.json"), rows)
    print(name, len(rows), report["total"], dict(reasons), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument(
        "stage", choices=("enroll", "wide", "calibrate", "draw", "grade", "verified-grade")
    )
    stage = arg.parse_args().stage
    if stage == "enroll":
        enroll()
    elif stage == "wide":
        freeze_wider()
    elif stage == "calibrate":
        calibrate()
    elif stage == "draw":
        draw([*bench.FRESH, *fresh()])
    elif stage == "verified-grade":
        grade(bench.FRESH, "verified-diagnostic", verified=True)
        grade(fresh(), "verified-fresh", verified=True)
    else:
        grade(bench.FRESH, "diagnostic")
        grade(fresh(), "fresh")
    sys.stdout.flush()

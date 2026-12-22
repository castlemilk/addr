"""Locate missing signed and surveyed folds in the frozen roof-segment pipeline."""

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import confirm_roof_faces as release
from . import validate_victorian_apexes as peaks
from .prepare_parallel_folds import saved

OUT = release.OUT
KINDS = (*release.model.trial.KINDS, "apex")
LABELS = ("drawn", "candidate skipped", "competing geometry", "no matching candidate")


def unique(p):
    arr = np.round(p, 5)
    return tuple(arr) if arr.ndim == 1 else tuple(sorted(map(tuple, arr)))


def compare(kind, truth, drawing, available, earlier, g):
    point = kind == "apex"
    key = "point" if point else "points"
    original = drawing["apexes"] if point else [r for r in drawing["lines"] if r["kind"] == kind]
    taken = set()
    labels = [LABELS[-1]] * len(truth)
    geometries = [None] * len(truth)
    pending = list(range(len(truth)))
    for label, bank in zip(LABELS[:3], (original, available, earlier), strict=True):
        poses = {}
        for row in bank:
            pos = row[key]
            uid = unique(pos)
            if uid not in taken:
                poses.setdefault(uid, pos)
        xy = list(poses.values())
        marks = [truth[i] for i in pending]
        pairs = (
            peaks.find(marks, xy, g)
            if point
            else release.old.human.line_match_pairs(
                (np.asarray(marks) * g).tolist(), (np.asarray(xy) * g).tolist()
            )
        )
        for m, n in pairs:
            i = pending[m]
            labels[i] = label
            geometries[i] = xy[n]
        assigned = {m for m, _ in pairs}
        pending = [p for m, p in enumerate(pending) if m not in assigned]
        # Earlier banks are exhausted. An identical candidate cannot explain a second mark.
        taken.update(poses)
    return labels, geometries


def references(job):
    tag, city, key = job
    if tag == "human":
        for _, scene, roof, edges, _, im in release.old.human.human_cases(Path("data")):
            g = release.draws()[tag, city, roof["id"]]["g"]
            marks = {k: [] for k in KINDS}
            for kind, pts in edges:
                if kind in marks:
                    marks[kind].append((np.c_[pts, [1, 1]] @ scene["meters_to_pixel"]).tolist())
            marks["apex"] = release.old.signed_junctions(scene, edges)
            yield roof["id"], im, Polygon(roof["ring"], roof.get("holes") or []), g, marks
    elif city == "Bern":
        for uid, im, roof, g, shift, tri in release.data.swiss(release.panel, key):
            yield uid, im, roof, g, release.data.labels.swiss_lines(tri, g, shift)
    else:
        r = release.draws()[tag, city, key]
        ref = saved(release.REFS)["rows"][key]
        im, roof, g, valleys, _ = release.old.prior.first.survey_truth(r, ref, release.panel)
        yield key, im, roof, g, {**ref["refs"], "valley": valleys, "apex": None}


def audit(job):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    tag, city, tile = job
    rule, weights = release.first.versions()
    result = []
    for uid, im, roof, g, truth in references(job):
        row = release.draws()[tag, city, uid]
        base, after = row["v31"], row["v32_1"]
        if release.old.data.cases.data.input_hash(im, roof, g) != row["input"]:
            raise ValueError("Candidate audit used different roof imagery")
        if tag == "human":
            raw = release.first.drawings()[tag, city, uid]["v32"]
        else:
            raw = release.model.trial.compute(im, roof, g, base, rule, weights)
        *_, full = release.model.features(im, roof, g, base, raw, training=True)
        axes = np.asarray([r["points"] for r in base["lines"]]).reshape(-1, 2, 2)
        tops = np.asarray([r["point"] for r in base["apexes"]]).reshape(-1, 2)
        for kind in KINDS:
            if not truth.get(kind):
                continue
            point = kind == "apex"
            bank = [r for r, _ in full[kind]]
            if point:
                proposed = [
                    r
                    for r in bank
                    if not len(tops) or np.linalg.norm(tops - r["point"], axis=1).min() * g >= 0.70
                ]
                earlier = bank
            else:
                proposed = [
                    r for r in bank if not release.model.coincide(np.asarray(r["points"]), axes, g)
                ]
                earlier = [*bank, *[r for r in after["lines"] if r["kind"] != kind]]
            labels, geo = compare(kind, truth[kind], after, proposed, earlier, g)
            for index, (label, pose, mark) in enumerate(
                zip(labels, geo, truth[kind], strict=True), 1
            ):
                result.append(
                    dict(
                        panel=tag,
                        region=city,
                        roof=uid,
                        feature=kind,
                        mark=index,
                        diagnosis=label,
                        reference=mark,
                        candidate=pose,
                        pixelSizeM=g,
                        lengthM=None if point else float(np.linalg.norm(np.subtract(*mark)) * g),
                        sourcePixels=None if point else float(np.linalg.norm(np.subtract(*mark))),
                    )
                )
    return result


def run():
    from ..scene_training import atomic_json

    jobs = [j for j in release.jobs() if j[0] in ("human", "confirmation")]
    with ProcessPoolExecutor(7) as pool:
        rows = [r for part in pool.map(audit, jobs) for r in part]
    measured = saved(OUT / "per-roof.json.gz")
    observed = Counter(
        (r["panel"], r["region"], r["roof"], r["feature"], r["diagnosis"]) for r in rows
    )
    for r in measured:
        if r["panel"] not in ("human", "confirmation"):
            continue
        for k in KINDS:
            if k not in r["v32.1"]:
                continue
            prefix = r["panel"], r["region"], r["id"], k
            if observed[(*prefix, "drawn")] != r["v32.1"][k]["matched"]:
                raise ValueError(
                    f"Diagnostic does not reproduce the frozen {k} matches for {r['id']}"
                )
    from .prepare_parallel_folds import compressed

    compressed(OUT / "candidate-diagnoses.json.gz", rows)
    with (OUT / "candidate-diagnoses.csv").open("w") as stream:
        w = csv.DictWriter(
            stream,
            fieldnames=(
                "panel",
                "region",
                "roof",
                "feature",
                "mark",
                "diagnosis",
                "lengthM",
                "sourcePixels",
                "pixelSizeM",
            ),
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for tag, city, kind in sorted({(r["panel"], r["region"], r["feature"]) for r in rows}):
        counts = Counter(
            r["diagnosis"]
            for r in rows
            if (r["panel"], r["region"], r["feature"]) == (tag, city, kind)
        )
        summary.setdefault(tag + " " + city, {})[kind] = {label: counts[label] for label in LABELS}
    atomic_json(
        OUT / "candidate-diagnoses.json",
        dict(
            model=release.old.digest(release.model.CARD),
            seal=release.old.digest(release.SEAL),
            groups=summary,
        ),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    run()

"""Registered development chips, competing endpoints and untouched geographic test enrolment."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import pitch_junction_evidence as previous
from .. import roof_line_field as field
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from . import pitch_junction_data as spans
from . import roof_face_labels as labels
from . import roof_line_field_data as parent
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .train_valley_junctions import registered_roofs

OUT = Path("docs/mooroolbark-residential/valley-endpoint-choice")
WORK = Path(".run/valley-endpoint-choice")
ROLES = ("valley", "ridge")


def baseline(job):
    """Recover floating-point topology failures in the legacy graph using a common eave."""
    from shapely import set_precision
    from shapely.errors import GEOSException

    from ..roof_skeleton_events import bounded_solver

    group, row = job
    try:
        return bench.baseline(job)
    except GEOSException:
        folder = aerial.WORK / group
        im, views = aerial.photographs(folder, row)
        g = row["g"]
        p, meta = aerial.small_roof_elbows.refine(im, shell(row), g)
        poly, _ = aerial.stepped_roof.refine(im, p, g, views=views, prior_method=meta["method"])
        for grid_m in (0.0001, 0.001, 0.005):
            quantized = set_precision(poly, grid_m / g)
            if quantized.geom_type != "Polygon" or quantized.is_empty:
                continue
            try:
                with bounded_solver():
                    graph = aerial.review(im, quantized, g, aerial.folded(im, quantized, g), views)
                write(
                    folder / "graphs" / (row["id"] + ".json"),
                    dict(g=g, **aerial.outline(quantized), graph=graph),
                )
                result = bench.baseline(job)
            except GEOSException:
                continue
            write(
                WORK / "geometry-retries" / (row["id"] + ".json"),
                dict(
                    id=row["id"],
                    group=group,
                    gridM=grid_m,
                    eaveShiftM=quantized.hausdorff_distance(poly) * g,
                ),
            )
            return result
        raise


def bases():
    for group in read(OUT / "enrollment.json")["groups"]:
        tasks = bench.jobs([group])
        paths = [bench.WORK / "before" / group / (r["id"] + ".json") for _, r in tasks]
        bench.parallel(
            baseline, [job for job, path in zip(tasks, paths, strict=True) if not path.is_file()]
        )
        print("Base", group, len(paths), flush=True)


def enrollment():
    sources = read(OUT / "test-sources.json")
    roster = OUT / "enrollment.json"
    if roster.exists():
        pinned = read(roster)["groups"]
        for tile, s in sources.items():
            group = s["split"]
            folder = aerial.WORK / group
            seal = pinned[group]
            if all(
                (folder / (key + ".json")).exists()
                and digest(folder / (key + ".json")) == seal[key]
                for key in ("inputs", "answers")
            ):
                continue
            ids = {uid for uid, _ in read(Path(s["folder"]) / (tile + ".roofs.json"))}
            aerial.QUOTAS[group] = (45, 25, 20)
            rows, answers = aerial.sample(tile, s, excluded_ids=ids - set(seal["ids"]))
            for key, value in (("inputs", rows), ("answers", answers)):
                raw = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()
                if hashlib.sha256(raw).hexdigest() != seal[key]:
                    raise ValueError("Restored source differs from frozen " + group + " " + key)
                (folder / (key + ".json")).write_bytes(raw)
        bases()
        return
    groups = {s["split"] for s in sources.values()}
    old = set()
    photo = set()
    for path in aerial.WORK.glob("*/inputs.json"):
        if path.parent.name not in groups:
            for row in read(path):
                old.add(row["id"])
                if row.get("photo"):
                    photo.add(row["photo"])
    for tile in read(spans.OUT / "development.json"):
        old.update(r["id"] for r in read(parent.WORK / (tile + ".json")))
    enrolled = set()
    enrolled_photos = set()
    receipts = {}
    for tile, s in sources.items():
        group = s["split"]
        aerial.QUOTAS[group] = (45, 25, 20)
        rows, answers = aerial.sample(tile, s, excluded_ids=old)
        ids = {r["id"] for r in rows}
        images = {r["photo"] for r in rows}
        assert len(ids) == len(images) == len(rows) and not (
            ids & (old | enrolled) or images & (photo | enrolled_photos)
        )
        enrolled.update(ids)
        enrolled_photos.update(images)
        folder = aerial.WORK / group
        write(folder / "inputs.json", rows)
        write(folder / "answers.json", answers)
        receipts[group] = dict(
            tile=tile,
            buildings=len(rows),
            ids=sorted(ids),
            inputs=digest(folder / "inputs.json"),
            answers=digest(folder / "answers.json"),
        )
    write(
        OUT / "enrollment.json",
        dict(previousBuildings=len(old), previousImages=len(photo), groups=receipts, overlap=0),
    )
    print("Enrolled", len(enrolled), flush=True)
    bases()


def extra_tile(job):
    tile, s = job
    cv2.setNumThreads(1)
    folder = Path(s["folder"])
    manifest = read(folder / "survey-partitions.json")
    assert (
        digest(folder / (tile + ".roofs.json")) == manifest["partitions"][tile]
        and manifest["source"] == s["survey"]["sha256"]
    )
    chips, rows = [], []
    for uid, im, poly, g, shift, tri in registered_roofs(folder, tile, s["primary"], fine=True):
        if len(tri) > 240 or (
            max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) * g > 48
        ):
            continue
        roof = poly.simplify(0.9 / g, preserve_topology=True)
        if roof.geom_type != "Polygon" or not roof.is_valid:
            continue
        chip, origin, step = field.chip(im, roof, g)
        truth = labels.swiss_lines(tri, g, shift)
        refs = [
            ((np.asarray(truth[k]).reshape(-1, 2, 2) - origin) / step).round(5).tolist()
            for k in (*ROLES, "hip")
        ]
        rows.append(dict(id=uid, g=g * step, refs=refs, hard=[]))
        chips.append(chip)
    if not rows:
        raise ValueError("No complete buildings on development sheet " + tile)
    dest = WORK / (tile + "-chips.npz")
    np.savez_compressed(dest, x=np.array(chips))
    record = WORK / (tile + "-rows.json")
    write(record, rows)
    print(tile, len(rows), sum(bool(r["refs"][0]) for r in rows), flush=True)
    return tile, dict(
        rows=digest(record),
        chips=digest(dest),
        roofs=len(rows),
        valleyRoofs=sum(bool(r["refs"][0]) for r in rows),
    )


def extra():
    with ProcessPoolExecutor(4) as pool:
        result = dict(pool.map(extra_tile, read(OUT / "train-sources.json").items()))
    write(OUT / "new-development.json", result)


def previous_drawing(group, row):
    uid = row["id"]
    path = aerial.WORK / group / "graphs" / (uid + ".json")
    core = read(bench.WORK / "before" / group / (uid + ".json"))
    assert core["eave"] == digest(path) and row["photo"] == core["photo"]
    im, views = aerial.photographs(aerial.WORK / group, row)
    roof = shell(read(path))
    g = row["g"]
    wide = field.additions(im, roof, g, core["lines"])
    pool = []
    auto, review = previous.predict(
        im, views, roof, g, core["lines"], wide, review=True, audit=pool
    )
    return im, views, roof, auto, review, pool


def mine(job):
    group, row = job
    cv2.setNumThreads(1)
    uid = row["id"]
    im, _, roof, base, _, pool = previous_drawing(group, row)
    x, origin, step = field.chip(im, roof, row["g"])
    answers = read(aerial.WORK / group / "answers.json")
    truth = bench.truth(row, answers[uid])
    refs = [
        ((np.array(truth[k]).reshape(-1, 2, 2) / row["g"] - origin) / step).round(5).tolist()
        for k in (*ROLES, "hip")
    ]
    # Keep likely competing spans from all families, including the currently automatic lines.
    pool = sorted(pool, key=lambda q: -q["score"])
    proposals = base + sum(([q for q in pool if q["kind"] == k][:60] for k in ROLES), [])
    hard = [((np.array(q["points"]) - origin) / step).round(4).tolist() for q in proposals]
    dest = WORK / "mined" / (uid + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, x=x)
    return dict(
        id=uid, g=row["g"] * step, refs=refs, hard=hard, tile=row["tile"], image=digest(dest)
    )


def mining():
    jobs = bench.jobs(["fit", "rankfit"])
    rows = bench.parallel(mine, jobs)
    assert len(rows) == len({r["id"] for r in rows})
    dest = WORK / "mined.json"
    write(dest, rows)
    write(
        OUT / "mining.json",
        dict(
            buildings=len(rows),
            candidates=sum(len(r["hard"]) for r in rows),
            records=digest(dest),
            parent=digest(previous.CARD),
        ),
    )
    print("Mined", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("enroll", "bases", "extra", "mine"))
    {"enroll": enrollment, "bases": bases, "extra": extra, "mine": mining}[
        parser.parse_args().stage
    ]()
    sys.stdout.flush()
    if sys.platform == "darwin":
        os._exit(0)

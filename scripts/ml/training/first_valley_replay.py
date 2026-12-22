"""Reproduce the paired baseline on separate calibration roofs and on the frozen panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .. import roof_cover_registration, roof_form_router
from . import first_valley_sources as data
from .roof_cover_drawings import pitched_input
from .terrace_rim_learning import photographed
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import WORK as PRIOR
from .validate_valley_geographies import compact, digest, read, write


def evaluation():
    result = []
    for group in ("survey", "local", "originals"):
        source = PRIOR / group
        seal = read(source / "seal.json")
        if digest(source / "roster.json") != seal["roster"]:
            raise ValueError("Changed target roster")
        for row in read(source / "roster.json"):
            if row["group"] == "unlabelled-address":
                continue
            file = source / (row["id"] + ".json")
            if digest(file) != seal["drawings"][row["id"]]:
                raise ValueError("Changed frozen paired drawing")
            result.append((row, read(file)["after"]))
    return result


def baseline(task):
    row, expected, split = task
    folder = data.WORK / "graphs" / split
    target = folder / (row["id"] + ".json")
    if split == "calibration" and target.exists():
        saved = read(target)
        if saved["id"] == row["id"] and saved["photo"] == row["image"]["sha256"]:
            return (
                int(not any(x["kind"] == "valley" for x in saved["graph"]["lines"]))
                if "graph" in saved
                else -1
            )
    roof, g, photo, optics, _ = photographed({**row, "registeredPhoto": None})
    frame = dict(g=g, photo=row["image"]["sha256"], **row["eave"])

    def pitched():
        return roof_cover_registration.resolve(
            photo, roof, g, pitched_input(frame, photo, roof), optics=optics
        )

    try:
        graph = roof_form_router.draw(
            photo,
            roof,
            g,
            pitched,
            optics=optics,
            include_wing_spans="paired-valleys",
            source_photo=frame["photo"],
        )
    except ValueError as exc:
        if split != "calibration" or "structural prior failed validation" not in str(exc):
            raise
        write(target, dict(id=row["id"], photo=frame["photo"], error=str(exc)))
        return -1
    if expected is not None and compact(graph) != expected:
        raise ValueError("Live parent differs from frozen comparison on " + row["id"])
    write(target, dict(id=row["id"], photo=frame["photo"], graph=graph))
    return not any(x["kind"] == "valley" for x in graph["lines"])


def run(split, workers):
    rs = evaluation() if split == "test" else [(r, None) for r in data.population("calibration")]
    with ProcessPoolExecutor(workers, initializer=initialise_runtime) as pool:
        count = 0
        failed = 0
        for i, b in enumerate(pool.map(baseline, ((r, a, split) for r, a in rs)), 1):
            count += int(b == 1)
            failed += int(b < 0)
            if i % 100 == 0:
                print(split, i, count, flush=True)
    print(
        split,
        len(rs),
        "without a valley",
        count,
        "ineligible baseline failures",
        failed,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("calibration", "test"))
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    initialise_runtime()
    run(a.split, a.workers)

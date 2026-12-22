"""Run each route from an identical image and immutable parent before scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import Polygon

from .. import roof_layered_pitches as model
from . import layered_pitch_sources as source
from .layered_pitch_sources import FRESH, OUT, WORK, digest, previous, read, write
from .validate_valley_geographies import compact

study = previous.study
PRED = WORK / "predictions"


def version():
    return dict(
        engine=model.weights()[0],
        parent=previous.fingerprint(),
        inputs=digest(OUT / "sample.json"),
        evaluator=digest(Path(__file__)),
        reference=digest(source.BASE),
    )


def datasets(new):
    if not new:
        return {**previous.jobs(True), **previous.jobs(False)}
    rows, manifest = source.reserve()
    seal = read(FRESH / "seal.json")
    if read(OUT / "sample.json") != manifest or seal["sample"] != digest(OUT / "sample.json"):
        raise ValueError("Changed sample")
    if any(digest(FRESH / "base" / (r["id"] + ".json")) != seal["files"][r["id"]] for r in rows):
        raise ValueError("Changed input")
    return {"reserved": rows}


def prepare(part, r):
    photo = study.image(r)
    uid = r["id"]
    if part in ("crossings", "unseen", "reserved"):
        root = {
            "reserved": FRESH,
            "unseen": previous.FRESH,
            "crossings": previous.cross.ROOT / r["tile"],
        }[part]
        raw = read(root / "base" / (uid + ".json"))
        if raw["sha"] != r["image"]["sha256"]:
            raise ValueError("Changed RGB")
        graph = raw["graph"]
        shape = Polygon(raw["shape"]["ring"], raw["shape"]["holes"])
        g = r["metresPerPixel"]
    else:
        graph, shape, g = study.original(part, r, photo)
    strict = model.parent.parent.joint.revise(graph, photo, shape, g)
    b = model.parent.revise(strict, photo, shape, g)
    if part != "reserved":
        old = read(previous.WORK / "outputs" / (uid + ".json"))
        if old["after"] != compact(b) or old["sha"] != r["image"]["sha256"]:
            raise ValueError("Parent replay mismatch " + uid)
    return b, photo, shape, g


def predict(job):
    part, r = job
    uid = r["id"]
    b, photo, shape, g = prepare(part, r)
    native = model.apply(b, photo, shape, g, mode="native")
    h = model.apply(b, photo, shape, g)
    for trial in [native, h]:
        for field in ("eaveKeypoints", "canopyEave", "shadowPlanes", "roofForm"):
            if trial.get(field) != b.get(field):
                raise ValueError("Outline or family changed " + uid)
        if uid in study.PROTECT and trial != b:
            raise ValueError("Changed control " + uid)
    info = h.get("layeredPitches")
    if info or native != b:
        write(WORK / "changes" / (uid + ".json"), dict(before=b, native=native, after=h))
    path = PRED / (uid + ".json")
    record = dict(
        id=uid,
        g=g,
        sha=r["image"]["sha256"],
        part=part,
        before=compact(b),
        native=compact(native),
        after=compact(h),
        layer=info,
        nativeRoute=native.get("layeredPitches"),
        returns=h.get("pitchReturns"),
        oldReturns=b.get("pitchReturns"),
        joint=h.get("jointPitches"),
        alignment=b.get("planeIntersections", {}).get("alignment"),
        abstained=b.get("source") == "abstain",
        ring=b.get("eaveKeypoints", {}).get("ring")
        if b.get("eaveKeypoints", {}).get("applied")
        else None,
    )
    write(path, record)
    return uid, digest(path)


def seal(new):
    return OUT / ("fresh-seal.json" if new else "replay-seal.json")


def run(new, workers):
    stamp = version()
    if new and read(seal(False))["version"] != stamp:
        raise ValueError("Must freeze before fresh run")
    jobs = [(k, r) for k, batch in datasets(new).items() for r in batch]
    for folder in [WORK / "changes", PRED]:
        folder.mkdir(exist_ok=True, parents=True)
    results = {}
    with ProcessPoolExecutor(workers, initializer=study.initialise_runtime) as pool:
        for i, (uid, h) in enumerate(pool.map(predict, jobs, chunksize=6), 1):
            results[uid] = h
            if i % 200 == 0:
                print(i, "drawings", flush=True)
    if stamp != version() or len(results) != len(jobs):
        raise ValueError("Incomplete batch or changed version")
    write(seal(new), dict(version=stamp, files=results))
    print(len(jobs), "sealed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.fresh, args.workers)

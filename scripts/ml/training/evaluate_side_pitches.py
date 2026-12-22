"""Compare with joint-pitches v1 on identical images, outlines and scoring rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import Polygon

from .. import roof_side_pitches as model
from .side_pitch_sources import FRESH, OUT, WORK, cross, digest, read, write
from .validate_valley_geographies import compact

study = cross.study
judge = study.judge
ARCHIVE = study.OUT / "review/cases.jsonl.gz"


def fingerprint():
    return dict(
        engine=model.weights()[0],
        parent=cross.trial.version(),
        comparison=digest(Path(__file__)),
        reference=digest(ARCHIVE),
        sample=digest(OUT / "sample.json"),
    )


def jobs(blind):
    if blind:
        seal = read(FRESH / "seal.json")
        manifest = read(OUT / "sample.json")
        if (
            seal["sample"] != digest(OUT / "sample.json")
            or manifest["previous"] != digest(ARCHIVE)
            or manifest["upstream"] != cross.trial.version()
            or manifest["roster"] != digest(FRESH / "roster.json")
        ):
            raise ValueError("Fresh sample changed")
        rows = read(FRESH / "roster.json")
        study.check_inputs(rows)
        if any(
            digest(FRESH / "base" / (r["id"] + ".json")) != seal["files"][r["id"]] for r in rows
        ):
            raise ValueError("Changed first pass")
        return {"unseen": rows}
    return {
        "crossings": read(cross.ROOT / "roster.json"),
        **study.groups(True),
        **study.groups(False),
    }


def predict(task):
    part, r = task
    uid = r["id"]
    photo = study.image(r)
    if part in ("crossings", "unseen"):
        root = FRESH if part == "unseen" else cross.ROOT / r["tile"]
        raw = read(root / "base" / (uid + ".json"))
        if raw["sha"] != r["image"]["sha256"]:
            raise ValueError("Changed input")
        graph = raw["graph"]
        shape = Polygon(raw["shape"]["ring"], raw["shape"]["holes"])
        g = r["metresPerPixel"]
    else:
        graph, shape, g = study.original(part, r, photo)
    strict = model.parent.joint.revise(graph, photo, shape, g)
    before = model.parent.revise(strict, photo, shape, g)
    after = model.revise(strict, photo, shape, g)
    for key in ("canopyEave", "shadowPlanes", "eaveKeypoints", "roofForm"):
        if after.get(key) != before.get(key):
            raise ValueError("Changed outline " + uid)
    if uid in study.PROTECT and before != after:
        raise ValueError("Protected drawing changed " + uid)
    info = after.get("sidePitches")
    if info:
        write(WORK / "changes" / (uid + ".json"), dict(before=before, after=after))
    out = WORK / "outputs" / (uid + ".json")
    write(
        out,
        dict(
            id=uid,
            part=part,
            g=g,
            sha=r["image"]["sha256"],
            before=compact(before),
            after=compact(after),
            side=info,
            joint=after.get("jointPitches"),
            returns=after.get("pitchReturns"),
            oldReturns=before.get("pitchReturns"),
            alignment=before.get("planeIntersections", {}).get("alignment"),
            abstained=before.get("source") == "abstain",
            ring=before.get("eaveKeypoints", {}).get("ring")
            if before.get("eaveKeypoints", {}).get("applied")
            else None,
        ),
    )
    return uid, digest(out)


def seal(blind):
    return OUT / ("fresh-seal.json" if blind else "replay-seal.json")


def freeze(blind):
    version = fingerprint()
    if blind and version != read(seal(False))["version"]:
        raise ValueError("Freeze before judging fresh roofs")
    tasks = [(part, r) for part, batch in jobs(blind).items() for r in batch]
    for k in ["changes", "outputs"]:
        (WORK / k).mkdir(exist_ok=True)
    files = {}
    with ProcessPoolExecutor(6, initializer=study.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(predict, tasks, chunksize=4), 1):
            files[uid] = sha
            if i % 200 == 0:
                print(i, "drawings", flush=True)
    if version != fingerprint() or len(files) != len(tasks):
        raise ValueError("Duplicate or changed drawings")
    write(seal(blind), dict(version=version, files=files))
    print(len(files), "sealed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    freeze(p.parse_args().fresh)

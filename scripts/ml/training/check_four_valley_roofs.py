"""Run the locked drawing on unseen roofs selected only for incidence of four valleys."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Polygon

from .. import roof_gable_returns as model
from . import compare_gable_returns as trial
from . import evaluate_joint_pitches as study
from . import extra_joint_pitches as earlier
from . import wider_valley_sources as data
from .crossing_holdout import ARCHIVE, ROOT, keys
from .joint_pitch_sources import OUT
from .validate_valley_geographies import compact, digest, read, write

DEST = OUT / "crossings"


def collect(job):
    city, tile = job
    root = ROOT / tile
    folder = root / city
    ids = read(ARCHIVE / city / "meetings.json")[tile]
    spec = read(folder / "source.json")
    if spec["tile"] != tile or spec["tiles"][tile]["edition"] != spec["buildings"]["edition"]:
        raise ValueError("Wrong epoch")

    def filtered(path):
        rows = read(path)
        if path.name.endswith(".roofs.json"):
            return [r for r in rows if r[0] in ids]
        return rows

    with patch.object(data, "WORK", root), patch.object(data, "read", filtered):
        data.prepare((spec, None, "four-valley-holdout-v1", False))
    rows = read(folder / "inputs.json")
    if {r["id"] for r in rows} != set(ids):
        raise ValueError("Incomplete crossing selection")
    return rows


def predict(row):
    uid = row["id"]
    root = ROOT / row["tile"]
    for k in ("graphs", "base", "output"):
        (root / k).mkdir(exist_ok=True)
    with patch.object(earlier, "ROOT", root):
        earlier.predict(row)
    z = read(root / "base" / (uid + ".json"))
    if row["image"]["sha256"] != z["sha"]:
        raise ValueError("Image mismatch")
    b = z["graph"]
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    photo = study.image(row)
    g = row["metresPerPixel"]
    h = model.joint.revise(b, photo, shape, g)
    h = model.revise(h, photo, shape, g)
    if h.get("eaveKeypoints") != b.get("eaveKeypoints"):
        raise ValueError("Eave changed")
    file = root / "output" / (uid + ".json")
    write(
        file,
        dict(
            sha=z["sha"],
            g=g,
            before=compact(b),
            after=compact(h),
            joint=h.get("jointPitches"),
            returns=h.get("pitchReturns"),
            alignment=b.get("planeIntersections", {}).get("alignment"),
            shadow=b.get("shadowPlanes"),
            abstained=b.get("source") == "abstain",
            ring=b.get("eaveKeypoints", {}).get("ring")
            if b.get("eaveKeypoints", {}).get("applied")
            else None,
        ),
    )
    return uid, digest(file)


def freeze():
    sig = trial.version()
    if sig != read(trial.seal(True))["code"]:
        raise ValueError("Weights changed after the untargeted sample")
    jobs = keys()
    with ProcessPoolExecutor(4, initializer=study.initialise_runtime) as pool:
        rows = [r for group in pool.map(collect, jobs) for r in group]
        study.check_inputs(rows)
        with gzip.open(trial.VIEW / "cases.jsonl.gz") as f:
            old = list(map(json.loads, f))
        if set(c["id"] for c in old) & set(r["id"] for r in rows) or set(
            c["sha"] for c in old
        ) & set(r["image"]["sha256"] for r in rows):
            raise ValueError("Duplicate building")
        write(ROOT / "roster.json", rows)
        manifest = dict(
            version=sig,
            selector=digest(Path(__file__).with_name("crossing_holdout.py")),
            roster=digest(ROOT / "roster.json"),
            inputs=[dict(id=r["id"], tile=r["tile"], sha=r["image"]["sha256"]) for r in rows],
            sources={
                tile: dict(
                    manifest=read(ROOT / tile / city / "source.json"),
                    answers=digest(ROOT / tile / city / "answers.json"),
                )
                for city, tile in jobs
            },
        )
        write(DEST / "sample.json", manifest)
        drawings = dict(pool.map(predict, rows))
    if len(drawings) != len(rows) or sig != trial.version():
        raise ValueError("Changed trial")
    write(DEST / "seal.json", dict(sample=digest(DEST / "sample.json"), drawings=drawings))
    print(len(rows), "crossings frozen", flush=True)


def score():
    locked = read(DEST / "seal.json")
    sample = read(DEST / "sample.json")
    if (
        sample["version"] != trial.version()
        or digest(DEST / "sample.json") != locked["sample"]
        or digest(ROOT / "roster.json") != sample["roster"]
    ):
        raise ValueError("Changed sample")
    cases = []
    for row in read(ROOT / "roster.json"):
        uid = row["id"]
        root = ROOT / row["tile"]
        path = root / "output" / (uid + ".json")
        if (
            digest(path) != locked["drawings"][uid]
            or digest(root / row["region"] / "answers.json")
            != sample["sources"][row["tile"]]["answers"]
        ):
            raise ValueError("Changed drawing or survey")
        pred = read(path)
        if pred["sha"] != digest(Path(row["image"]["path"])):
            raise ValueError("Changed image")
        with patch.object(study.judge, "WORK", root):
            c = study.judge.format_case(row, pred, {}, {})
        if len(c["reference"]) < 4:
            raise ValueError("Unexpected survey")
        c.update(
            targeted=True,
            sourceTown=row["region"],
            examples=True,
            changes=[pred["joint"]] if pred["joint"] else [],
            info=dict(
                joint=pred["joint"],
                returns=pred["returns"],
                alignment=pred["alignment"],
                shadow=pred["shadow"],
            ),
            beforeRing=pred["ring"],
            fittedRing=pred["ring"],
            noPair=[],
            suggestions=[],
            newCandidates=[],
            roleReviews={},
            withNomination=dict(score=c["after"]["score"]),
            abstained=pred["abstained"],
        )
        print(
            c["name"],
            c["before"]["family"],
            bool(c["changes"]),
            *[
                tuple(c[k]["score"][s] for s in ("marks", "misses", "false", "coveredM"))
                for k in ("before", "after")
            ],
            flush=True,
        )
        cases.append(c)
    path = DEST / "cases.jsonl.gz"
    path.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in cases
            ).encode(),
            mtime=0,
        )
    )
    groups = {
        city: study.aggregate([c for c in cases if c["sourceTown"] == city])
        for city in sorted({r["sourceTown"] for r in cases})
    }
    groups["all"] = study.aggregate(cases)
    print(groups, flush=True)
    write(
        DEST / "result.json",
        dict(groups=groups, seal=digest(DEST / "seal.json"), casesSha256=digest(path)),
    )


if __name__ == "__main__":
    freeze()
    score()

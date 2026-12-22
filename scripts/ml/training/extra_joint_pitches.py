"""Census of the remaining eligible roofs on the four held-out tiles, kept separate."""

import signal
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import joint_pitch_sources as source
from . import wider_valley_sources as survey
from .validate_valley_geographies import digest, read, write

ROOT = source.WORK / "extension"


def reserve(city):
    original = source.FRESH / city
    folder = ROOT / city
    folder.mkdir(parents=True, exist_ok=True)
    spec = read(original / "source.json")
    for name in ["bern.citygml.zip", spec["tile"] + ".tif"]:
        path = folder / name
        if not path.exists():
            path.symlink_to((original / name).resolve())
    if not (folder / "inputs.json").exists():
        with patch.object(survey, "WORK", ROOT):
            survey.prepare((spec, None, source.SALT, False))
    rows = read(folder / "inputs.json")
    if [r["id"] for r in rows[:100]] != [r["id"] for r in read(original / "inputs.json")]:
        raise ValueError("Changed roster order")
    return rows[100:]


class SkeletonTimeout(TimeoutError):
    """The shared straight-skeleton library failed to return."""


def expired(_signal, frame):
    while frame is not None:
        if frame.f_globals.get("__name__", "").startswith("py_straight_skeleton"):
            raise SkeletonTimeout("Shared skeleton did not finish within 45 s")
        frame = frame.f_back
    raise TimeoutError("Unexpected timeout outside the skeleton solver")


def predict(row):
    # A mesh hole touching the outside ring can make the shared skeleton
    # loop forever. Preserve every label, and score both sides as blank.
    with patch.object(source, "FRESH", ROOT):
        previous = signal.signal(signal.SIGALRM, expired)
        try:
            signal.alarm(45)
            return source.predict(row)
        except SkeletonTimeout as exc:
            dest = ROOT / "graphs" / (row["id"] + ".json")
            if dest.exists():
                raise
            graph = dict(lines=[], roofFaces=[], visibleSeams=[], source="abstain", error=str(exc))
            write(dest, dict(id=row["id"], sha=row["image"]["sha256"], graph=graph))
            print("Shared abstention", row["id"], str(exc), flush=True)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        return source.predict(row)


def collect():
    with ProcessPoolExecutor(4, initializer=source.prev.initialise_runtime) as pool:
        rows = [r for part in pool.map(reserve, sorted(source.TILES)) for r in part]
    main = read(source.FRESH / "roster.json")
    earlier = read(source.prior.WORK / "roster.json")
    for key in (lambda r: r["id"], lambda r: r["image"]["sha256"]):
        keys = set(map(key, rows))
        if len(keys) != len(rows) or keys.intersection(map(key, main + earlier)):
            raise ValueError("Repeat in census")
    write(ROOT / "roster.json", rows)
    spec = dict(
        roster=digest(ROOT / "roster.json"),
        model=source.fingerprint(),
        sources={
            k: dict(
                answers=digest(ROOT / k / "answers.json"), roofs=sum(r["region"] == k for r in rows)
            )
            for k in source.TILES
        },
    )
    record = source.OUT / "extension.json"
    if record.exists() and read(record) != spec:
        raise ValueError("Changed census")
    write(record, spec)
    for k in ("base", "graphs"):
        (ROOT / k).mkdir(exist_ok=True)
    hashes = {}
    with ProcessPoolExecutor(7, initializer=source.prev.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(predict, rows), 1):
            hashes[uid] = sha
            if i % 50 == 0:
                print(i, "of", len(rows), flush=True)
    if spec["model"] != source.fingerprint() or len(hashes) != len(rows):
        raise ValueError("Changed inputs")
    write(ROOT / "seal.json", dict(sample=digest(record), drawings=hashes))


if __name__ == "__main__":
    collect()

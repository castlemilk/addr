"""Reserve an independent set before training. Only the judge opens its answers."""

from pathlib import Path

from . import gate_eave_height as gate
from . import judge_eave_height as prev
from . import reserve_eave_height as archive
from .reserve_eave_height import digest, read, save

OUT = archive.OUT.parent / "eave-shade"
WORK = archive.WORK.parent / "eave-shade"
SPLIT = OUT / "split.json"
FOLDER = prev.trial.history.LOCAL
FILE = FOLDER / "fresh-inputs.jsonl.gz"
LABEL = FOLDER / "fresh-labels.jsonl.gz"
PRIOR = prev.trial.LOCAL
__all__ = [
    "OUT",
    "WORK",
    "SPLIT",
    "archive",
    "read",
    "save",
    "digest",
    "prev",
    "PRIOR",
    "reserve",
    "new",
    "LABEL",
]


def new():
    h = prev.trial.history.cities
    if digest(FOLDER / "sources.json") != h.SEAL:
        raise ValueError("Wrong source archive")
    spec = read(FOLDER / "sources.json")["fresh"]
    if digest(FILE) != spec["inputs"] or digest(LABEL) != spec["labels"]:
        raise ValueError("Unexpected input or target hash")
    xs = list(h.stream(FILE))
    if len(xs) != spec["count"]:
        raise ValueError("Incomplete batch")
    return xs


def reserve():
    if (
        digest(prev.REPORT) != gate.PIN
        or read(prev.trial.LOCK) != prev.trial.signature()
        or read(archive.SPLIT) != archive.verify()
    ):
        raise ValueError("Stale parent")
    batches = (
        read(archive.HOLD)["groups"]
        | archive.prior.roster()
        | {k: read(v.MANIFEST)["cases"] for k, v in archive.GROUPS.items()}
        | {"cities": read(prev.trial.history.SPLIT)["cases"]}
    )
    xs = new()
    batches["additional"] = [[r["id"], r["tile"], r["image"]["sha256"]] for r in xs]
    for col in range(3):
        seen = set()
        for k, s in batches.items():
            tmp = {r[col] for r in s if r[col] is not None}
            if tmp & seen or (col != 1 and k != "local" and len(tmp) != len(s)):
                raise ValueError(("Duplicate source", k, col, len(tmp & seen)))
            seen.update(tmp)
    return dict(
        parent=gate.PIN,
        files={
            str(f): digest(f)
            for f in (
                archive.SPLIT,
                archive.HOLD,
                prev.trial.LOCK,
                prev.trial.first.batch.FORECAST,
                prev.trial.PRED,
                PRIOR,
                FILE,
                LABEL,
                OUT / "packet.json",
                Path(__file__),
            )
        },
        groups={k: [len(s), len({r[1] for r in s if r[1]})] for k, s in batches.items()},
        cases=batches["additional"],
    )


if __name__ == "__main__":
    info = reserve()
    save(SPLIT, info)
    print(info["groups"])

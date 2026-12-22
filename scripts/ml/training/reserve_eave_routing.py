"""Reserve four independent sites before examining a new image or reading answers."""

from pathlib import Path
from unittest.mock import patch

from . import freeze_eave_alternatives as old
from . import prepare_eave_alternatives as previous
from . import reserve_eave_evidence as bank
from .reserve_eave_evidence import digest, read, save

OUT = Path("docs/roof-model-loops/eave-routing")
CACHE = Path(".run/roof-model-loop/eave-routing")
TOWNS = ("Grenchen", "Oberwil", "Rorschach", "Wetzikon")
PRIOR = "117f1e3d4762f5b0befa6cfc9dde0460d75e9bc911bde09d98cbbb466d3e393d"
REPORT = "609d7659c4db3dcca5d22122d9629b613408309b10ed244c92ff510fd0f308d7"


def verify():
    old.verify()
    if (
        digest(old.LOCK) != PRIOR
        or old.signature() != read(old.LOCK)
        or digest(old.OUT / "report.json") != REPORT
    ):
        raise ValueError("Altered baseline")


def history():
    fit = read(old.parent.FIRST / "fit.json")
    path = previous.CACHE / "pool/allocation.json"
    if digest(path) != read(old.OUT / "allocation.json")["pool"]:
        raise ValueError("Archived allocation changed")
    return [
        *fit["fit"],
        *fit["validation"],
        *read(old.parent.FIRST / "allocation.json")["items"],
        *read(old.parent.OUT / "allocation.json")["items"],
        *read(path)["items"],
        *read(old.base.PRIOR / "checks.json"),
    ]


def check(items, past):
    if len(items) != 32 or any(sum(r["site"] == s for r in items) != 8 for s in TOWNS):
        raise ValueError("Unbalanced sites")
    for k in ("tile", "uid", "sha"):
        got = {r[k] for r in items}
        if got & {r[k] for r in past} or (k != "tile" and len(got) != 32):
            raise ValueError("Reused " + k)


def main():
    verify()
    past = history()
    used = {r["tile"] for r in past}
    uids = {r["uid"] for r in past}
    choose, eligible = bank.choose, bank.eligible

    def remaining(site, seen):
        for entry in eligible(site, seen | uids):
            if entry[1].stem not in used:
                yield entry

    if (OUT / "allocation.json").exists():
        raise ValueError("Already allocated")
    with patch.multiple(
        bank,
        OUT=OUT,
        CACHE=CACHE,
        TEST=TOWNS,
        eligible=remaining,
        choose=lambda towns: choose(towns, large=8, small=0),
    ):
        bank.reserve()
    rows = read(OUT / "allocation.json")["items"]
    check(rows, past)
    save(
        OUT / "reservation.json",
        dict(
            earlier=PRIOR,
            allocation=digest(OUT / "allocation.json"),
            source=digest(Path(__file__)),
            buildings=len(rows),
            sheets=len({r["tile"] for r in rows}),
            previousSheets=len(used),
            sharedSheets=0,
            sharedIds=0,
            sharedPhotos=0,
        ),
    )


if __name__ == "__main__":
    main()

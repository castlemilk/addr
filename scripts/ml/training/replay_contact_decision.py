"""Freeze all decisions before any test target is opened. Reuse the unmodified shortlist."""

from collections import Counter
from pathlib import Path

from shapely import from_wkt

from ..roof_contact_detector import gate, weights
from .collect_contact_rows import TESTS, load
from .measure_section_relief import relief_bank
from .section_contact_data import DEST, OUT, WORK, digest, manifest, read, write

EVAL = (*TESTS, "local", "wide", "fresh")


def freeze(g, w):
    records, x = load(g)
    if g == "fresh":
        manifest(g)
    h = None if g == "local" else relief_bank(g)
    frozen = []
    for r in records:

        def select(z, row=r):
            if row["j"] is None:
                return dict(action="no proposal", pick=row["prior"])
            i = row["position"]
            return gate.decide(
                from_wkt(row["p"]),
                row["edge"],
                row["ring"],
                row["j"],
                row["g"],
                row["prior"],
                x[i],
                z[i] if z is not None else None,
                w,
                clearance=row["clearance"],
                complete=g != "local",
            )

        pic, full = select(None), select(h)
        if g == "local" and (pic["pick"] != r["prior"] or full["pick"] != r["prior"]):
            raise ValueError("Unmapped expansion")
        frozen.append(dict(uid=r["uid"], key=r["key"], photo=pic, after=full))
    print(g, Counter(q["after"]["action"] for q in frozen))
    path = WORK / (g + "-drawings.json")
    write(path, frozen)
    return dict(
        rows=len(records),
        data=digest(WORK / (g + "-contact.json")),
        pred=digest(path),
        surface=digest(WORK / (g + "-relief.json")) if h is not None else None,
    )


def run():
    model = weights()
    checks = {g: freeze(g, model) for g in EVAL}
    prior = read(OUT / "predictions.json")
    # Protected local cases were excluded before ranking. Preserve their original components.
    write(
        DEST / "predictions.json",
        dict(
            rows=prior["rows"],
            changes=prior["changes"],
            model=digest(DEST / "model.json"),
            base=digest(OUT / "predictions.json"),
        ),
    )
    write(
        DEST / "freeze.json",
        dict(
            groups=checks,
            local=digest(DEST / "predictions.json"),
            model=digest(DEST / "model.json"),
            code=digest(Path(__file__)),
            fresh=digest(WORK / "fresh.json"),
        ),
    )


if __name__ == "__main__":
    run()

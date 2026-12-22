"""Search every sealed submission for a concealed paired shift. No visual references."""

from pathlib import Path

from shapely import Polygon

from .. import roof_eave_translation as detector
from . import freeze_eave_alternatives as trial
from .prepare_eave_alternatives import OUT, base, digest, parent, read, save


def sources(rows):
    selected = {r["code"]: r for r in rows if r["group"] in ("sample", "challenge")}
    for a, _p, rgb, _z, near in trial.sample.sources():
        yield selected[a["code"]], rgb, near
    previous = {(r["group"], r["code"]): r for r in rows if r["group"] in ("first", "confirm")}
    for group in ("first", "confirm"):
        for a, _p, rgb, _z, near in parent.capture(group == "confirm"):
            yield previous[group, a["code"]], rgb, near
    for r, (old, near) in zip((r for r in rows if "layer" in r), parent.archive(), strict=True):
        if any(old[k] != r[k] for k in ("group", "uid", "layer", "index", "sha", "p")):
            raise ValueError("Unmatched assessment")
        yield r, base.photo(base.audit.frozen.data.CHIPS / (r["uid"] + ".png"), r["sha"]), near


def main():
    trial.verify()
    if read(trial.LOCK) != trial.signature():
        raise ValueError("Unsealed trial")
    records = read(OUT / "predictions.json")
    inspected = set()
    found = []
    for r, rgb, near in sources(records):
        key = (r["group"], r["code"])
        if key in inspected:
            raise ValueError(key)
        inspected.add(key)
        decision = r["actions"]["chosen"]
        q = detector.alternative(Polygon(r["p"]), rgb, r["g"], near, decision)
        if q:
            found.append(
                dict(
                    group=r["group"],
                    code=r["code"],
                    uid=r["uid"],
                    sha=r["sha"],
                    prior=decision["status"],
                    **q,
                )
            )
    if len(records) != len(inspected):
        raise ValueError("Missing records")
    save(
        OUT / "translation.json",
        dict(
            checked=len(inspected),
            lock=digest(trial.LOCK),
            source=digest(Path(__file__)),
            detector=digest(Path(detector.__file__)),
            cases=found,
        ),
    )
    print(len(found), "competing shifts on", len(inspected), "submissions")


if __name__ == "__main__":
    main()

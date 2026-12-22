"""Run and seal lower roof geometry before a judge can use the new survey references."""

from pathlib import Path

from shapely import from_wkt

from .. import roof_oblique_detector as detector
from .collect_oblique_eaves import DEV, EVAL, choices, previous, records, stamps
from .oblique_examples import extra, versions
from .reserve_oblique_roofs import CACHE, DEST, OUT, digest, include_wave, prev, read, write


def seal():
    w = read(OUT / "model.json")
    if (
        w["versions"] != detector.versions()
        or w["extra"] != versions()
        or w["sources"] != {g: stamps(g) for g in DEV}
    ):
        raise ValueError("Stale training")
    seen = {r["uid"] for g in DEV for r in [*records(g)[0], *extra(g)]}
    tiles = {t for k in DEV for t, *_ in prev.manifest(k)}
    if tiles & {t for t, *_ in read(OUT / "reserve.json")["tiles"]}:
        raise ValueError("Training tiles used")
    sums = {}
    for g in EVAL:
        rows, base = previous(g)
        ids = {r["uid"] for r in rows}
        if seen & ids:
            raise ValueError(("Test overlap", g))
        seen.update(ids)
        obs = choices(g)
        changes = {}
        for i, old in enumerate(base):
            if old.get("endScore") is None or i not in obs:
                continue
            row = rows[i]
            if obs[i]["uid"] != row["uid"]:
                raise ValueError("Reordered inputs")
            updated = detector.correct(from_wkt(row["p"]), row["edge"], old, obs[i]["choices"], w)
            if updated is not old:
                changes[i] = updated
        path = OUT / (g + "-changes.json")
        write(path, changes)
        sums[g] = dict(
            rows=len(rows),
            buildings=len(ids),
            changes=digest(path),
            evidence=digest(CACHE / (g + ".json")),
            updated=len(changes),
        )
        print(g, len(rows), len(changes))
    original = DEST / "predictions.json"
    if any(a["action"] in ("check", "draw", "prior draft") for a in records("local")[1]):
        raise ValueError("Changed local routing")
    write(
        OUT / "predictions.json",
        dict(read(original), base=digest(original), model=digest(OUT / "model.json")),
    )
    write(
        OUT / "sealed.json",
        dict(
            model=digest(OUT / "model.json"),
            source=digest(OUT / "baseline.json"),
            output=sums,
            local=digest(OUT / "predictions.json"),
            freezer=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    with include_wave():
        seal()

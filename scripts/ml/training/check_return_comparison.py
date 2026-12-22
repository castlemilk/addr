"""Check all frozen review suggestions for a closer edge at the garden."""

from pathlib import Path

import cv2
from shapely import Polygon, from_wkt

from .. import roof_return_comparison as model
from . import score_extension_check as check
from .freeze_extension_check import OUT, SETS, digest, jobs, prior, read, write
from .reserve_extension_check import CACHE
from .review_wall_sections import data
from .score_lower_sections import measure


def inspect(g):
    draws = read(OUT / (g + "-drawings.json"))
    i = 0
    changes = {}
    n = 0
    eligible = 0
    for job, (t, entries, near, _) in zip(jobs(g), prior.inputs(prior.DEST / g), strict=True):
        assert t == job[1]
        bank = grid = None
        for local, a in enumerate(entries):
            k = str(i)
            i += 1
            prev = draws.get(k, {}).get("proposed")
            if not prev:
                continue
            n += 1
            if len(prev["part"]) != 4 or prev.get("clearance") != "clear":
                continue
            eligible += 1
            if bank is None:
                bank = prior.src.collected(job)
                grid = prior.raster(job[-1])
            uid = a["uid"]
            b = bank[local]
            if b["uid"] != uid:
                raise ValueError("Different subject")
            rgb = cv2.imread(str(prior.CHIPS / (uid + ".png")))[:, :, ::-1].copy()
            z = prior.geo.grid(rgb, 0.125, grid, b["origin"], 0.5)
            res = model.compare(from_wkt(a["p"]), rgb, z, 0.125, prev, b["bank"], near[uid])
            if res:
                res["nearest"] = min(
                    (round(Polygon(res["part"]).distance(x) * 0.125, 4) for x in near[uid]),
                    default=None,
                )
                changes[k] = res
    return dict(inspected=n, rectangles=eligible, changes=changes)


def main():
    check.check()
    results = {g: inspect(g) for g in SETS}
    for g, r in results.items():
        rows = read(CACHE / (g + "-scores.json"))
        for k, alt in r["changes"].items():
            case = rows[int(k)]
            a, b = next(
                (a, b)
                for a, b in data(case["tile"])
                if a["uid"] == case["uid"] and b["kind"] == case["kind"]
            )
            near = next(
                others[a["uid"]]
                for tile, _, others, _ in prior.inputs(prior.DEST / g)
                if tile == case["tile"]
            )
            alt.update(
                uid=a["uid"],
                before=case["proposed"],
                after=measure(from_wkt(a["p"]), from_wkt(b["reference"]), alt, 0.125, near),
            )
            assert not alt["after"]["neighbour"]
            print(g, k, a["uid"], alt["before"], alt["after"], alt["sides"])
    print(
        sum(v["inspected"] for v in results.values()),
        sum(v["rectangles"] for v in results.values()),
    )
    write(
        OUT / "return-check.json",
        dict(
            groups=results, model=digest(Path(model.__file__)), locked=digest(OUT / "locked.json")
        ),
    )


if __name__ == "__main__":
    main()

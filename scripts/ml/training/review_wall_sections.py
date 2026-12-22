"""Build a local, read-only comparison of every changed drawing and its survey."""

import json
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image
from shapely import Polygon, from_wkt

from .freeze_wall_sections import CACHE, CHIPS, EVAL, OUT, read
from .judge_wall_agreement import check, more
from .reserve_wall_roofs import ROOT, prev


@lru_cache(maxsize=1)
def data(t):
    return list(
        zip(
            read(ROOT / (t + "-inputs.json"))["items"],
            read(ROOT / (t + "-labels.json")),
            strict=True,
        )
    )


def photo(path):
    with Image.open(path) as im:
        return dict(path=os.path.relpath(path, OUT), size=list(im.size))


def record(g, r):
    a, b = next(
        (a, b) for a, b in data(r["tile"]) if a["uid"] == r["uid"] and b["kind"] == r["kind"]
    )
    ref = from_wkt(b["reference"])
    p = from_wkt(a["p"])
    return dict(
        id=r["id"],
        group=g,
        kind=r["kind"],
        tile=r["tile"],
        ref=list(ref.exterior.coords),
        base=list(p.exterior.coords),
        **photo(CHIPS / (a["uid"] + ".png")),
    )


def examples():
    changes = []
    for g in (more.NAME, *EVAL):
        choices = read(OUT / (g + "-changes.json"))
        selected = read(OUT / (g + "-review.json"))
        for r in read(CACHE / (g + "-scores.json")):
            if not r["changed"] and r["id"] != "B81B1318":
                continue
            v = record(g, r)
            k = str(r["index"])
            if k in choices:
                item = choices[k]["pick"]
                changes.append(
                    dict(
                        **v,
                        outline=item["outline"],
                        before=r["before"],
                        after=r["after"],
                        label="Shortlisted" if k in selected else "Wider search",
                        source=item["source"],
                    )
                )
                if r["id"] == "7FF7ADDB":
                    z = next(t for t in read(OUT / "steps.json") if t["uid"] == r["uid"])
                    changes.append(
                        dict(
                            **dict(v, id="7FF7ADDB-detail", base=item["outline"]),
                            outline=z["candidate"]["outline"],
                            before=z["before"],
                            after=z["after"],
                            label="Follow-up",
                            source="Straight edge",
                        )
                    )
            if r["id"] == "B81B1318":
                z = read(OUT / "oblique-shadows.json")[k]
                poly = from_wkt(
                    next(
                        a["p"]
                        for a, b in data(r["tile"])
                        if a["uid"] == r["uid"] and b["kind"] == r["kind"]
                    )
                )
                old = poly.buffer(1e-8).union(Polygon(z["prior"])).buffer(-1e-8)
                changes.append(
                    dict(
                        **dict(v, base=list(old.exterior.coords)),
                        outline=z["fit"]["outline"],
                        **r["shadow"],
                        label="Shadow test",
                        source="Angled edge",
                    )
                )
    for r in read(OUT / "draft-only.json")["validation"]:
        path = CHIPS.parent.parent / "chips" / (r["uid"] + ".png")
        p = next(
            list(from_wkt(a["p"]).exterior.coords)
            for t, s, *_ in prev.manifest("validation")
            for a, b in zip(prev.inputs(t, s)[0], prev.labels(t, s), strict=True)
            if a["uid"] == r["uid"] and b["kind"] == "intact"
        )
        changes.append(
            dict(
                id=r["uid"][3:11],
                group="validation",
                kind="intact",
                base=p,
                ref=p,
                outline=r["pick"]["outline"],
                label="Calibration",
                source="Draft agreement",
                **photo(path),
            )
        )
    order = [
        "1C114425",
        "7FF7ADDB-detail",
        "B81B1318",
        "E6AAB4D5-C",
        "0762ED52",
        "ED65A404",
        "7FF7ADDB",
        "A8C9FF1B",
        "E0CDFB84",
        "F38CBD98",
    ]
    changes.sort(key=lambda r: order.index(r["id"]) if r["id"] in order else 99)
    return changes


def main():
    check()
    rows = examples()
    assert len(rows) == 34 and len({r["id"] for r in rows}) == len(rows)
    tpl = Path(__file__).with_name("wall_review.html").read_text()
    (OUT / "index.html").write_text(
        tpl.replace("__CASES__", json.dumps(rows, separators=(",", ":")))
    )
    print(len(rows), "review panels")


if __name__ == "__main__":
    main()

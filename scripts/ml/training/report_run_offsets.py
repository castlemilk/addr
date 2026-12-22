"""Publish a local comparison from the sealed scores. The review cannot feed prediction."""

import csv
import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon

from .reserve_run_offsets import OUT, PRIOR, SPLIT, WORK, digest, read


def trace(w):
    # Native pixel read of 231 after scoring. Clip the lower surface at the upper one.
    upper = Polygon([(215, 112), (267, 119.8), (253.3, 217), (200.5, 209.6)])
    lower = (
        Polygon(
            [
                (162, 155.7),
                (213, 163.15),
                (250, 209),
                (253.9, 213.4),
                (275.6, 220.5),
                (265.2, 280.5),
                (195.5, 270.2),
                (196.5, 262.7),
                (146.8, 255.2),
            ]
        )
        - upper
    )
    assert lower.is_valid and lower.geom_type == "Polygon" and lower.intersection(upper).area < 1e-8
    z = dict(
        id="231",
        source=w["photo"],
        sha=w["sha"],
        unit="native image pixels, x right, y down from top left",
        scale=w["g"],
        status="AI reading after review • excluded from training and scores",
        upper=[list(upper.exterior.coords), []],
        lower=[list(lower.exterior.coords), []],
        confidence={
            "upper": "high for visible edges",
            "lower": "medium overall, low for the return under the tree",
        },
        height="Inferred from visible edges only. No measured levels.",
    )
    (OUT / "levels-231.json").write_text(json.dumps(z, indent=2) + "\n")
    return z


def main():
    if digest(WORK / "review.json") != read(OUT / "results.json")["items"]:
        raise ValueError("Changed scores")
    rows = read(WORK / "review.json")
    sources = read(PRIOR / "split.json")["rows"] | read(SPLIT)["archive"]
    target = read(PRIOR / "reach.json")["cases"]
    data = {}
    with (OUT / "items.csv").open("w", newline="") as f:
        sheet = csv.writer(f)
        fields = ["iou", "maxM", "missing", "extra", "falseAdd", "falseCut", "contact", "changed"]
        sheet.writerow(["id", "set", "focus", "source", "name", "stage", "reference", *fields])
        for k, r in rows.items():
            w = sources[r["source"]]
            p = Path(w["photo"])
            if digest(p) != w["sha"]:
                raise ValueError(p)
            with Image.open(p) as im:
                size = im.size
            z = {a: b for a, b in r.items() if a not in ("trials", "picks")}
            z.update(size=size, src=os.path.relpath(p, OUT), focus=k in target)
            if k == "231":
                z["level"] = trace(w)
            for name, stage in [("saved", "values"), ("prior AI", "alternate")]:
                for s, v in r.get(stage, {}).items():
                    ref = name if stage == "alternate" else r["group"]
                    sheet.writerow(
                        [
                            k,
                            r["group"],
                            int(k in target),
                            r["source"],
                            r["title"],
                            s,
                            ref,
                            *[v[j] for j in fields],
                        ]
                    )
            data[k] = z
    template = Path(__file__).with_name("review_run_offsets.html").read_text()
    assert (
        template.count("__CASES__") == 1
        and len(data) == 405
        and sum(r["focus"] for r in data.values()) == 27
    )
    (OUT / "index.html").write_text(
        template.replace(
            "__CASES__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    print("Built", len(rows), "records")


if __name__ == "__main__":
    main()

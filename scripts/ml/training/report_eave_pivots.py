"""Read-only, same-frame browser review. No proposal or label flows back to prediction."""

import csv
import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import assess_eave_pivots as held
from . import compare_eave_pivots as angle
from .data_level_contours import dump
from .reserve_eave_pivots import INPUT, OUT, base, digest, read, seal


def main():
    if (
        digest(held.ITEMS) != read(held.SCORE)["items"]
        or digest(angle.ITEMS) != read(angle.SCORE)["items"]
    ):
        raise ValueError("Scores changed")
    original = read(held.ITEMS)
    alternative = read(angle.ITEMS)
    frames = read(INPUT)["photos"]
    targets = read(base.PRIOR / "reach.json")["cases"]
    master = read(OUT.parent / "landmark-eaves" / "landmarks.json")
    data = {}
    fields = ("iou", "maxM", "extra", "missing", "falseAdd", "falseCut", "contact", "changed")
    with (OUT / "items.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["key", "group", "name", "mode", "source", "view", "decision", "status", *fields]
        )
        for k, z in original.items():
            w = frames[z["source"]]
            p = Path(w["photo"])
            if digest(p) != w["sha"]:
                raise ValueError(p)
            with Image.open(p) as im:
                size = im.size
            r = {
                a: b
                for a, b in z.items()
                if a in ("source", "title", "mode", "group", "truth", "reason", "firstFailure")
            }
            r.update(
                src=os.path.relpath(p, OUT), size=size, focus=k in targets, values={}, drawings={}
            )
            for tag in ("before", "simple", "learned", "trial", "diagnostic", "final", "tilt"):
                row = alternative[k] if tag == "tilt" else z
                stage = "final" if tag == "tilt" else tag
                r["drawings"][tag] = row["drawings"][stage]
                score = r["values"][tag] = row["values"][stage]
                writer.writerow(
                    [
                        k,
                        z["group"],
                        z["title"],
                        z.get("mode", ""),
                        z["source"],
                        tag,
                        z["reason"],
                        z["firstFailure"],
                        *[score[a] for a in fields],
                    ]
                )
            match = master.get(p.stem)
            if (
                match
                and match["state"] == "supported"
                and match["vicmap"] == w["sha"]
                and z["group"] == "edited"
            ):
                shifted = translate(Polygon(*z["truth"]), *match["pixels"])
                r["registered"] = dump(shifted)
                r["offset"] = match["metres"]
                r["errors"] = [match["priorError"], match["testError"]]
                if k == "235":
                    seal(
                        OUT / "alignment.json",
                        dict(
                            source=w["sha"],
                            estimate=r["offset"],
                            groundError=r["errors"],
                            support=len(match["support"]),
                            reserved=len(match["test"]),
                            view="Post-score diagnostic only",
                            registered=r["registered"],
                        ),
                    )
            if k == "235":
                # Post-exposure photo reading, only available to the report.
                from math import dist

                points = [[165.0, 277.0], [242.0, 318.0]]
                r["marks"] = points
                note = dict(
                    source=w["sha"],
                    id=k,
                    points=points,
                    coordinates="native Vicmap pixels, left then right, x right and y down",
                    authority="AI reading after scoring, with prior exposure",
                    confidence="medium at the corner next to the blue bin, medium at the white cover",
                    revision=1,
                    split="replay only",
                    eligible=False,
                    uncertainty="Dark path and white canopy obscure the fascia. The local edge is clearer than either endpoint.",
                    original=[
                        round(dist(a, b) * w["g"], 3)
                        for a, b in zip(points, z["truth"][0][1::-1], strict=True)
                    ],
                    registered=[
                        round(dist(a, b) * w["g"], 3)
                        for a, b in zip(points, r["registered"][0][1::-1], strict=True)
                    ],
                )
                seal(OUT / "photo-check.json", note)
            data[k] = r
    assert (
        len(data) == 623
        and len([v for v in data.values() if v["values"]["final"]["changed"]]) == 57
    )
    template = Path(__file__).with_name("review_eave_pivots.html").read_text()
    assert template.count("__CASES__") == 1
    (OUT / "index.html").write_text(
        template.replace(
            "__CASES__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    print(len(data), "comparisons")


if __name__ == "__main__":
    main()

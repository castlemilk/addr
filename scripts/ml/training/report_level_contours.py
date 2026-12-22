"""Static reader. Compare geometry on one unshifted frame. References never become inputs."""

import csv
import json
import os
from pathlib import Path

from shapely import Polygon

from .reserve_level_contours import OUT, WORK, digest, read


def main():
    tables = read(OUT / "comparison.json")
    if digest(WORK / "items.json") != tables["items"]:
        raise ValueError("Stale results")
    review = {r["id"]: r for r in read(OUT / "readings.json")["rows"]}
    proposals = {r["code"]: r for r in read(WORK / "predictions.json")}
    checks = read(WORK / "items.json")
    records = {}
    for r in checks:
        k = r["id"]
        p = OUT / r["photo"]
        if r.get("sha") and digest(p) != r["sha"]:
            raise ValueError(k)
        r["drawings"]["truth"] = r["truth"]
        if k in review:
            r["reader"] = review[k]
            if any(not Polygon(q).is_valid for q in review[k]["parts"]):
                raise ValueError(k)
        case = tables["misses"].get(k, {})
        best = case.get("best")
        if best:
            r["rank"] = best["rank"]
            r["drawings"]["best"] = proposals[r["code"]]["offers"][r["rank"] - 1]["shape"]
            r["values"]["best"] = best
        if k in tables["misses"]:
            r["priority"] = True
        records[k] = r
    corpus = read(OUT / "levels.json")["rows"] + read(OUT / "check-levels.json")["rows"]
    for r in corpus:
        if digest(r["photo"]) != r["sha"]:
            raise ValueError(r["id"])
        records[r["id"]] = dict(
            id=r["id"],
            group=r["role"],
            title=r["id"] + " · " + r["role"].capitalize(),
            photo=os.path.relpath(r["photo"], OUT),
            size=[768, 768],
            reader=dict(note=r["note"], parts=r["parts"], confidence=r["confidence"]),
            drawings=dict(before=r["primary"], truth=r["full"]),
            values={},
            annotation=True,
        )
    out = OUT / "items.csv"
    with out.open("w") as f:
        keys = [
            "id",
            "group",
            "version",
            "maxM",
            "iou",
            "missing",
            "extra",
            "changed",
            "falseAdd",
            "falseCut",
            "outsideM2",
            "contact",
            "near",
            "rank",
        ]
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        for r in checks:
            for method, res in r["values"].items():
                writer.writerow(
                    dict(res, id=r["id"], group=r["group"], near=r["near"], version=method)
                )
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(
        dict(rows=records, scores=tables["scores"]),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    (OUT / "index.html").write_text(template.replace("EMBEDDED_PAYLOAD", data))
    print(len(records), "records")


if __name__ == "__main__":
    main()

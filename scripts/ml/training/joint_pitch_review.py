"""Review the frozen images and audit coverage for every mark, including the original pair."""

import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .compare_gable_returns import VIEW
from .evaluate_joint_pitches import (
    FIRST,
    GREEN,
    LUGANO,
    OUT,
    PARENT,
    SECOND,
    WORK,
    judge,
    release,
    source,
)
from .validate_valley_geographies import digest, read, write
from .valley_span_metrics import measure


def per_arm(rows):
    with gzip.open(PARENT / "cases.jsonl.gz") as stream:
        earlier = {r["id"]: r for r in map(json.loads, stream) if r["id"] in (FIRST, SECOND)}
    table = []
    for c in rows:
        if not (c["changes"] or c["id"] in (GREEN, LUGANO)):
            continue
        g = c["g"]
        stages = {"before": c["before"], "after": c["after"]}
        if c["id"] in earlier:
            stages["previous"] = earlier[c["id"]]["before"]
        results = {}
        for k, q in stages.items():
            lines = judge.metric_lines([v for v in q["lines"] if v["kind"] == "valley"], g)
            results[k] = [
                measure([(np.asarray(r) * g).tolist()], lines)["coveredM"] for r in c["reference"]
            ]
            if abs(sum(results[k]) - q["score"]["coveredM"]) > 0.001:
                raise ValueError("Per-arm audit disagrees with benchmark")
        for i, line in enumerate(c["reference"]):
            table.append(
                dict(
                    id=c["id"],
                    mark=i + 1,
                    length=round(float(np.linalg.norm(np.diff(line, axis=0)) * g), 5),
                    previousM=round(results["previous"][i], 5) if "previous" in results else "",
                    beforeM=round(results["before"][i], 5),
                    afterM=round(results["after"][i], 5),
                )
            )
        if c["id"] == SECOND:
            was = stages["before"]["score"]["matchIndices"]
            numbers = {k: round(float(np.sum([v[i] for i in was])), 5) for k, v in results.items()}
            write(
                OUT / "original-pair.json",
                dict(id=c["id"], marks=[i + 1 for i in was], metres=numbers),
            )
            print(numbers, flush=True)
    with (OUT / "marked-lengths.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def photo(c):
    uid = c["id"]
    if uid.startswith("edit-"):
        return Path("data/roof-surface-images") / c["sha"][:2] / (c["sha"] + ".png")
    if c["group"] == "signed-fold-test":
        return Path(".run/mooroolbark-vicmap-local/chips") / (uid + ".png")
    if c.get("targeted"):
        root = WORK / "crossing" / c["tile"]
    elif c.get("balanced"):
        root = source.prior.WORK
    elif c.get("extension"):
        root = WORK / "extension"
    elif c.get("fresh"):
        root = source.FRESH
    else:
        root = release.FRESH
    return root / c["sourceTown"] / (uid + ".png")


def build():
    file = VIEW / "cases.jsonl.gz"
    if digest(file) != read(OUT / "checked.json")["casesSha256"]:
        raise ValueError("Changed review cases")
    with gzip.open(file) as f:
        rows = list(map(json.loads, f))
    extra = OUT / "crossings/cases.jsonl.gz"
    if extra.exists():
        if digest(extra) != read(OUT / "crossings/result.json")["casesSha256"]:
            raise ValueError("Changed crossing review")
        with gzip.open(extra) as f:
            rows.extend(map(json.loads, f))
        from .audit_pitch_returns import audit

        previews = audit()
        for c in rows:
            if c["id"] in previews:
                c["rejectedFit"] = previews[c["id"]]
    per_arm(rows)
    merged = OUT / "review"
    index = read(VIEW / "fresh-index.json")
    for c in rows:
        if c.get("targeted"):
            index[c["id"]] = dict(region=c["sourceTown"], tile=c["tile"], sha=c["sha"])
    write(merged / "fresh-index.json", index)
    judge.write_register(rows, destination=merged, mode="jointpitches")
    (merged / "cases.jsonl.gz").write_bytes(
        gzip.compress(
            "".join(
                json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in rows
            ).encode(),
            mtime=0,
        )
    )
    subset = []
    ids = [FIRST, SECOND, LUGANO, GREEN, "edit-" + GREEN]
    subset.extend(next(c for c in rows if c["id"] == key) for key in ids)
    subset.extend(
        c
        for c in rows
        if c["id"] not in ids
        and (
            c["changes"]
            or c["group"].startswith("signed")
            or c.get("targeted")
            or c.get("sarnen")
            or (c["fresh"] and c["after"]["score"]["misses"])
        )
    )
    photos = {}
    for c in subset:
        path = photo(c)
        if digest(path) != c["sha"]:
            raise ValueError("Photo changed " + c["id"])
        photos[c["id"]] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    html = (OUT.parent / "wider-valley-validation/review.html").read_text()
    marker = "const embedded = null;"
    if html.count(marker) != 1:
        raise ValueError("Review template changed")
    obj = json.dumps(
        dict(model="jointpitches", cases=subset, photos=photos),
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    (OUT / "review.html").write_text(html.replace(marker, "const embedded = " + obj + ";"))
    print(len(rows), "scored,", len(subset), "in the offline review")


if __name__ == "__main__":
    build()

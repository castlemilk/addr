"""Export review links for missing branches after inference. Never supplies training data."""

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon

REPORT = Path("docs/mooroolbark-residential/valley-outlets")
BASE = "http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation?model=valleyoutlets#"


def verified(file, expected):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed evidence {file}")
    return list(map(json.loads, gzip.decompress(raw).splitlines()))


def audit():
    results = json.loads((REPORT / "comparison.json").read_text())
    model = json.loads((REPORT / "weights.json").read_text())
    rows = verified(REPORT / "cases.jsonl.gz", results["casesSha256"])
    prior = json.loads((REPORT.parent / "valley-forks/comparison.json").read_text())
    baseline = {
        r["id"]: r
        for r in verified(REPORT.parent / "valley-forks/cases.jsonl.gz", prior["casesSha256"])
    }
    held_keys = [set(r[k] for r in rows) for k in ("id", "sha", "tile")]
    for split in ("train", "calibration"):
        labels = verified(
            REPORT / (split + "-annotations.jsonl.gz"), model["training"][split]["sha256"]
        )
        verified(
            REPORT / (split + "-branch-pairs.jsonl.gz"), model["pairTraining"][split]["sha256"]
        )
        for seen, k in zip(held_keys, ("id", "sha", "tile"), strict=True):
            keys = {r[k] for r in labels}
            if seen & keys:
                raise ValueError(f"Overlapping {k} in {split}")
            seen.update(keys)

    register = []
    counts = Counter()
    for c in rows:
        old = baseline[c["id"]]
        if (
            c["before"] != old["after"]
            or c["sha"] != old["sha"]
            or c["reference"] != old["reference"]
        ):
            raise ValueError("Baseline, reference or capture changed")
        if c["lost"]:
            raise ValueError("Regression in the matched set")
        g = c["g"]
        if c.get("boundary", {}) and c["boundary"].get("returnFit"):
            border = c["boundary"]
            ring = Polygon(border["ring"], border["holes"])
            if not ring.is_valid:
                raise ValueError("Invalid front projection")
            tips = [Point(v["points"][-1]) for v in c["after"]["lines"] if v["kind"] == "valley"]
            for join in border["returnFit"]["corners"][::3]:
                if min(p.distance(Point(join)) for p in tips) * g > 0.001:
                    raise ValueError("Loose outlet")
            for v in c["after"]["lines"]:
                if not ring.buffer(0.001 / g).covers(LineString(v["points"])):
                    raise ValueError("Fold outside eave")
        if c["group"] != "survey":
            continue
        for j in c["noPair"]:
            state = (
                "recovered"
                if j in c["recovered"]
                else "candidate only"
                if j in c["newCandidates"]
                else "no candidate"
            )
            counts[state] += 1
            register.append(
                dict(
                    roof=c["name"],
                    id=c["id"],
                    reference=j + 1,
                    lengthMetres=round(LineString(c["reference"][j]).length * g, 3),
                    result=state,
                    review=BASE + c["id"],
                )
            )
    register.sort(key=lambda r: (r["result"], -r["lengthMetres"], r["id"]))
    with (REPORT / "missing-branches.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=register[0].keys())
        writer.writeheader()
        writer.writerows(register)
    print("Verified references, splits, eave and matched lines", len(rows), counts)
    print(
        "Length by status",
        {s: round(sum(v["lengthMetres"] for v in register if v["result"] == s), 2) for s in counts},
    )


if __name__ == "__main__":
    audit()

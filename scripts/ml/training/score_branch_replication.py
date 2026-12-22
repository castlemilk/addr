"""Open the reserved mesh labels only after all 400 replicated predictions are sealed."""

import gzip
import json
from unittest.mock import patch

from .branch_plane_confirm import OUT, TILES, WORK, study, verify
from .validate_valley_geographies import digest, read, write


def score():
    manifest = read(OUT / "sample.json")
    seal = read(WORK / "seal.json")
    if (
        study.fingerprint() != manifest["model"]
        or seal["sample"] != digest(OUT / "sample.json")
        or digest(WORK / "roster.json") != manifest["roster"]
    ):
        raise ValueError("Changed replication inputs")
    rows = read(WORK / "roster.json")
    verify(rows)
    for key in TILES:
        if digest(WORK / key / "answers.json") != manifest["sources"][key]["answers"]:
            raise ValueError("Unregistered survey")
    cases = []
    for row in rows:
        uid = row["id"]
        file = WORK / "checked" / (uid + ".json")
        if digest(file) != seal["drawings"][uid]:
            raise ValueError("Changed drawing")
        pred = read(file)
        if pred["sha"] != row["image"]["sha256"] or pred["id"] != uid:
            raise ValueError("Mispaired drawing")
        with patch.object(study.judge, "WORK", WORK):
            c = study.judge.format_case(row, pred, {}, {})
        a, b = [set(c[k]["score"]["matchIndices"]) for k in ("before", "after")]
        c.update(
            changes=pred["changes"],
            info=pred["info"],
            recovered=sorted(b - a),
            lost=sorted(a - b),
            sourceTown=row["region"],
        )
        cases.append(c)
    summary = {}
    for city in ["all", *TILES]:
        group = [r for r in cases if city == "all" or r["sourceTown"] == city]
        if len(group) != (400 if city == "all" else 100):
            raise ValueError(city)
        summary[city] = dict(
            **study.old.old.old.old.old.old.aggregate(group),
            recovered=sum(len(c["recovered"]) for c in group),
            lost=sum(len(c["lost"]) for c in group),
        )
    out = OUT / "cases.jsonl.gz"
    out.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in cases
            ).encode(),
            mtime=0,
        )
    )
    write(
        OUT / "comparison.json",
        dict(groups=summary, seal=digest(WORK / "seal.json"), casesSha256=digest(out)),
    )
    print(summary["all"])


if __name__ == "__main__":
    score()

"""Local report for the locked scores. Only reproject a saved label in the diagnostic view."""

import csv
import json
from pathlib import Path

from .capture_eave_pairs import OUT, WORK, digest, read


def assemble():
    for f, h in read(OUT / "assessment.json")["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    if digest(WORK / "motion-predictions.json") != read(OUT / "motion-lock.json")["predictions"]:
        raise ValueError("Unverified motion trial")
    db = read(WORK / "joined.json")
    if db["summary"] != read(OUT / "comparison.json") | read(OUT / "replay.json"):
        raise ValueError("Inconsistent summary")
    photo = read(OUT / "photo-scores.json")
    if photo["source"] != digest(WORK / "joined.json"):
        raise ValueError("Photo replay drift")
    lines = []
    for r in db["rows"]:
        if digest(OUT / r["photo"]) != r["sha"]:
            raise ValueError(r["id"])
        if r["kind"] != "local":
            continue
        a = r["alignment"]
        if extra := photo["rows"].get(r["id"]):
            r["drawings"].update(extra["drawings"])
            r["targets"][r["group"] + "_review"]["values"].update(extra["values"])
        r["drawings"]["shifted"] = [
            [[x + a["shift"][0], y + a["shift"][1]] for x, y in a["saved"][0]],
            [[[x + a["shift"][0], y + a["shift"][1]] for x, y in h] for h in a["saved"][1]],
        ]
        r["drawings"]["saved"] = a["saved"]
        row = dict(
            id=r["id"],
            title=r["title"],
            group=r["group"],
            disagreement=a["before"] is not None and a["before"] < 0.8,
            review=a["category"],
            review_before=a["before"],
            review_after=a["after"] if a["status"] != "weak" else None,
            auto_status=r["status"]["final"],
        )
        for i, axis in enumerate("xy"):
            row["camera_" + axis + "_m"] = r["motion"][i] if r["registration"] else None
            row["diagnostic_" + axis + "_m"] = (
                r["learned"]["motion"][i] if r["learned"]["valid"] else None
            )
        for field, reference, names in [
            (
                "saved",
                r["group"],
                ("before", "atlas", "parallel", "joint", "colour", "residual", "final"),
            ),
            (
                "photo",
                r["group"] + "_review",
                (
                    "before",
                    "atlas",
                    "view",
                    "colour_photo",
                    "parallel_photo",
                    "realign",
                    "reproject",
                    "corner_view",
                ),
            ),
        ]:
            t = r["targets"].get(reference)
            for name in names:
                values = t["values"][name] if t else {}
                row[f"{field}_{name}_miss"] = values["maxM"] > 0.35 if values else None
                for f in ["maxM", "falseAdd", "falseCut", "iou", "coverage", "missing", "extra"]:
                    row[f"{field}_{name}_{f}"] = values.get(f)
        lines.append(row)
    if len(lines) != 190 or sum(r["disagreement"] for r in lines) != 114:
        raise ValueError("Cohorts")
    with (OUT / "items.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(db, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "index.html").write_text(template.replace("__PACKET__", payload))


if __name__ == "__main__":
    assemble()

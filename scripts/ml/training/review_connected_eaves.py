"""Per-item queue for native annotation, after all counts are frozen. Does not supply model input."""

import csv
import io
from pathlib import Path

from . import diagnose_connected_eaves as diagnostic
from . import final_connected_eaves as final
from .reserve_connected_eaves import OUT, digest, read

TABLE = OUT / "edit-review.csv"


def build():
    for f, h in read(OUT / "decision.json")["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    photos = read(diagnostic.REPORT)["records"]
    rows = read(final.DETAIL)["edited"]
    stream = io.StringIO(newline="")
    dest = csv.writer(stream)
    dest.writerow(
        [
            "Item",
            "Source ID",
            "Before overlap %",
            "Trial overlap %",
            "Before worst gap m",
            "Trial worst gap m",
            "Miss",
            "False addition",
            "False cut",
            "Reference vertices lost",
            "Excess m²",
            "Missing m²",
            "Direction of discrepancy",
            "Minimum possible gap after shift m (lower bound)",
            "Trial action",
            "Check next",
        ]
    )

    def priority(r):
        q = r["values"]["after"]
        return (q["maxM"] <= 0.35, -q["maxM"])

    for r in sorted(rows, key=priority):
        n = r["number"]
        before = r["values"]["before"]
        v = r["values"]["after"]
        limit = photos[str(n)]["after"]["minimum"]
        action = (
            "Keep as regression control"
            if v["maxM"] <= 0.35
            else (
                "Check connected corners and roof levels"
                if limit > 0.350001
                else "Check capture alignment and local shape"
            )
        )
        task = {
            236: "Trace highest hip, side wing and lower wrap separately",
            250: "Confirm canopy recess and narrow patio join",
            231: "Check capture date and raised block before alignment",
        }
        dest.writerow(
            [
                n,
                r["code"],
                round(before["iou"] * 100, 4),
                round(v["iou"] * 100, 4),
                before["maxM"],
                v["maxM"],
                v["maxM"] > 0.35,
                v["falseAdd"],
                v["falseCut"],
                r["lost"]["lost"],
                v["extra"],
                v["missing"],
                r["category"]["after"],
                round(limit, 6),
                r["status"],
                task.get(n, action),
            ]
        )
    return stream.getvalue()


if __name__ == "__main__":
    table = build()
    if len(list(csv.reader(io.StringIO(table)))) != 57:
        raise ValueError("Missing rows")
    TABLE.write_bytes(table.encode("utf-8-sig"))
    print("56 reviewed entries", digest(TABLE))

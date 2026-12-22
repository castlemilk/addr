"""Review each remaining overrun. Reference-based ranking is for diagnostics only."""

import csv
from io import StringIO
from pathlib import Path

from . import judge_eave_realign as first
from . import result_eave_realign as final
from .diagnose_visible_eaves import DIAG
from .reserve_eave_realign import OUT, digest, read, source

REPORT = OUT / "overruns.csv"


def export():
    for path, doc in ((first.DETAIL, first.REPORT), (final.DETAIL, final.REPORT)):
        if digest(path) != read(doc)["files"][str(path)]:
            raise ValueError(path)
    geom = {r["code"]: r for r in read(final.square.PRED)["local"]}
    records = {r["number"]: r for r in read(final.DETAIL)["edited"]}
    diagnostics = {r["number"]: r for r in read(first.DETAIL)["edited"]}
    camera = read(source.REG)
    targets = sorted(
        [r for r in read(DIAG)["rows"] if r["kind"] in ("excess", "both")],
        key=lambda r: -r["outsideM2"],
    )
    if len(targets) != 34:
        raise ValueError("Different cohort")
    output = StringIO()
    w = csv.writer(output)
    w.writerow(
        [
            "Roof",
            "Error",
            "Old overlap (%)",
            "Final overlap (%)",
            "Outside 35 cm band (m²)",
            "Missing beyond band (m²)",
            "Photo fit",
            "Offset estimate (m)",
            "Improving edge proposals",
            "Would pass with a single proposal",
            "View",
            "Archive key",
        ]
    )
    for t in targets:
        n = t["number"]
        r = records[n]
        if not source.poly(geom[r["code"]]["shapes"]["after"]).equals(
            source.poly(geom[r["code"]]["shapes"]["before"])
        ):
            raise ValueError("Recompute area")
        d = diagnostics[n]["better"]
        c = camera[r["code"]]
        w.writerow(
            [
                n,
                t["kind"],
                *[round(100 * r["values"][k]["iou"], 3) for k in ("before", "after")],
                t["outsideM2"],
                t["missingM2"],
                c["status"],
                c.get("length", ""),
                len(d),
                "Yes" if any(v["maxM"] <= 0.35 for v in d) else "No",
                f"index.html#{n}",
                r["code"],
            ]
        )
    return output.getvalue()


if __name__ == "__main__":
    result = export().encode()
    if REPORT.exists() and REPORT.read_bytes() != result:
        raise ValueError(REPORT)
    REPORT.write_bytes(result)
    print(digest(Path(REPORT)))

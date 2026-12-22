"""Reopen weights and reproduce both frozen runs. Emit an item-level, map-frame comparison."""

import csv
import io

from . import apply_surface_roles as revised
from . import assess_surface_roles as assess
from . import audit_surface_roles as audit
from . import judge_surface_roles as judge
from . import predict_surface_roles as pred
from .reserve_surface_roles import OUT, read

SHEET = OUT / "roofs.csv"


def sheet(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    stages = ["before", "final", "scope"]
    cols = ["iou", "maxM", "missing", "extra", "falseAdd", "falseCut", "contact"]
    writer.writerow(
        ["roof", "set", "priority"]
        + [f"{s}_{m}" for s in ("before", "first", "revised") for m in cols]
        + ["inside_sections", "missing_beyond_masks_m2"]
    )
    for k in sorted(rows, key=int):
        r = rows[k]
        writer.writerow(
            [k, r["group"], r["priority"]]
            + [r["values"][s][m] for s in stages for m in cols]
            + [r["revised"]["isolated"], r["revised"]["noRegion"]]
        )
    return buf.getvalue()


def verify():
    one = pred.predict()
    assert one == read(pred.PRED) and pred.export(one) == read(pred.SURFACES)
    print("Reproduced first predictions", len(one))
    first, metrics = judge.evaluate()
    assert first == read(judge.RESULTS) and metrics == read(judge.STATS)
    two = revised.get()
    assert two == read(revised.RESULT) and pred.export(two["local"]) == read(revised.EXPORT)
    print("Reproduced scoped outputs", len(two["local"]), len(two["archive"]))
    items, metrics = assess.assess()
    assert items == read(assess.ITEMS) and metrics == read(assess.SCORES)
    assert audit.audit() == read(audit.STATS)
    for stage, results in [(one, "first"), (two["local"], "scope")]:
        for k, frame in stage.items():
            assert len(frame["surfaces"]) > 0, (results, k)
    return items


if __name__ == "__main__":
    rows = verify()
    text = sheet(rows)
    if not SHEET.exists():
        SHEET.write_text(text)
    assert SHEET.read_text() == text
    print("Reproduced both comparisons, export and cover detection audit.")

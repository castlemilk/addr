"""Local review of actual predictions, with separate survey-only diagnostics."""

import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon, from_wkt

from . import confirm_section_planes as last
from .confirm_section_planes import trial
from .review_wall_sections import data as photos

ORDER = [
    "BD87D747",
    "673D4C1B",
    "E288D0AF",
    "92002CC2",
    "2C520177",
    "5EEFD21F",
    "606A4CE5",
    "4248751D",
]
OUT = trial.OUT
SEEN = trial.prior.NAME


def records(group):
    base = last.OUT if group == last.NAME else OUT
    plans = trial.read(base / (group + ".json"))
    rows = trial.read(trial.bank.CACHE / (group + "-planes.json"))
    start = {}
    for r in rows:
        mode = (
            "sections" if r["before"] == r["planes"] and r["sections"] != r["planes"] else "before"
        )
        t = r["tile"]
        i = r["index"]
        start.setdefault(t, i)
        changed = r[mode] != r["planes"]
        viable = r["viable"] and not r["before"]["recovered"]
        if not changed and not (
            group in (trial.NAME, trial.first.NAME, SEEN, last.NAME) and viable
        ):
            continue
        uid = r["uid"]
        inp, ref = next(
            (b, y) for b, y in photos(t) if b["uid"] == uid == y["uid"] and y["kind"] == r["kind"]
        )
        p = from_wkt(inp["p"])
        truth = from_wkt(ref["reference"])
        plan = plans.get(str(i), {})

        def line(key, p=p, truth=truth, plan=plan, r=r):
            shape = Polygon(plan[key]["outline"]) if plan.get(key) else p
            if abs(shape.intersection(truth).area / shape.union(truth).area - r[key]["iou"]) > 1e-7:
                raise ValueError("Drawing mismatch")
            return dict(**r[key], ring=list(shape.exterior.coords))

        audit = None
        if not changed:
            raw = trial.read(trial.prior.CACHE / (group + "-" + t + ".json"))["records"][
                i - start[t]
            ]
            if raw["uid"] != uid:
                raise ValueError("Photo mismatch")
            candidates = [
                dict(**trial.measure(p, truth, q, 0.125, []), ring=q["outline"])
                for q in raw["candidates"]
            ]
            audit = max((q for q in candidates if q["recovered"]), key=lambda q: q["iou"])
        path = trial.data.CHIPS / (uid + ".png")
        with Image.open(path) as im:
            size = im.size
        q = plan.get("planes") or plan.get("question") or {}
        yield dict(
            id=uid[3:11],
            tile=t,
            group=group,
            index=i,
            kind=r["kind"],
            size=size,
            path=os.path.relpath(path, OUT),
            changed=changed,
            first=mode == "sections",
            before=line(mode),
            after=line("planes"),
            ref=list(truth.exterior.coords),
            audit=audit,
            use=q.get("possibleUse"),
            reason=q.get("reason"),
            support=q.get("support"),
            eligible=viable,
        )


def build():
    last.verify()
    cases = [r for group in (*trial.GROUPS, last.NAME) for r in records(group)]
    cases.sort(key=lambda r: ORDER.index(r["id"]) if r["id"] in ORDER else len(ORDER))
    if len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Duplicate short ID")
    archive = trial.read(OUT / "report.json")
    metrics = dict(
        replay=archive["transfer"],
        round=archive["unused"],
        fresh=trial.read(last.OUT / "report.json")["allNew"],
    )
    here = Path(__file__).parent
    css = (
        (here / "attachment_review.html")
        .read_text()
        .split("</style>")[0]
        .replace("Which roofs are attached?", "Lower roofs and detached covers")
    )
    body = (
        (here / "section_roles.html")
        .read_text()
        .replace("__ROWS__", json.dumps(cases, allow_nan=False))
        .replace("__RESULTS__", json.dumps(metrics, allow_nan=False))
    )
    (OUT / "index.html").write_text(css + body)
    print(len(cases), "cards", sum(r["changed"] for r in cases), "changed")


if __name__ == "__main__":
    build()

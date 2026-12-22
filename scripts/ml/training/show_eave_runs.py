"""Render the actual locked choices. Survey-assisted diagnostics are never scored as predictions."""

import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon, from_wkt

from . import check_eave_transfer as run
from .review_wall_sections import data

ORDER = ["AE39111B", "713B01EE", "E29E5D02", "D89AE248", "7A855159", "89F8B0B2"]


def examples():
    run.verify()
    rows = []
    for g in run.GROUPS:
        plan = run.read(run.OUT / (g + ".json"))
        prev = run.read(run.old.CACHE / (g + "-options.json"))["rows"]
        shifts = {}
        for r in run.read(run.CACHE / (g + "-final.json")):
            t = r["tile"]
            shifts.setdefault(t, r["index"])
            changed = r["before"] != r["final"]
            if not changed and not (
                r["viable"] and not r["final"]["recovered"] and g in (*run.first.NEW, run.NAME)
            ):
                continue
            k = r["index"]
            uid = r["uid"]
            a, y = next(
                (a, y) for a, y in data(t) if a["uid"] == uid == y["uid"] and r["kind"] == y["kind"]
            )
            p, ref = from_wkt(a["p"]), from_wkt(y["reference"])
            d = plan.get(str(k), {})

            def outline(key, d=d, r=r, prev=prev, k=k, p=p, ref=ref):
                b = prev[k]["auto"] or d.get(key)
                poly = Polygon(b["outline"]) if b else p
                if abs(poly.intersection(ref).area / poly.union(ref).area - r[key]["iou"]) > 1e-6:
                    raise ValueError(r["uid"])
                return dict(**r[key], ring=list(poly.exterior.coords))

            path = run.data.CHIPS / (uid + ".png")
            with Image.open(path) as photo:
                size = photo.size
            case = dict(
                group=g,
                id=uid[3:11],
                tile=t,
                path=os.path.relpath(path, run.OUT),
                size=size,
                ref=list(ref.exterior.coords),
                before=outline("before"),
                final=outline("final"),
                separate=[v["part"] for v in d.get("separate", [])],
                changed=changed,
                why=(d.get("final") or {}).get("support"),
            )
            if not changed:
                bank = run.read(run.CACHE / (g + "-" + t + ".json"))["records"][k - shifts[t]]
                if bank["uid"] != uid:
                    raise ValueError(k)
                proposals = [
                    dict(**run.measure(p, ref, q, 0.125, []), ring=q["outline"])
                    for q in bank["candidates"]
                ]
                case["audit"] = max(
                    (v for v in proposals if v["recovered"]), key=lambda v: v["iou"]
                )
            rows.append(case)
    return sorted(rows, key=lambda r: ORDER.index(r["id"]) if r["id"] in ORDER else len(ORDER))


def build():
    cases = examples()
    here = Path(__file__).parent
    css = (
        (here / "attachment_review.html")
        .read_text()
        .split("</style>")[0]
        .replace("Which roofs are attached?", "Following the lower eave")
    )
    body = (
        (here / "eave_runs.html")
        .read_text()
        .replace("__ROWS__", json.dumps(cases, allow_nan=False))
    )
    (run.OUT / "index.html").write_text(css + body)
    print(len(cases), "comparisons")


if __name__ == "__main__":
    build()

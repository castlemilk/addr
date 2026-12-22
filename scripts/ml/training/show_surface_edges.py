"""Read-only inspection of the locked outlines and the actual pre-filtered sample strips."""

import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from . import check_surface_edges as run
from .check_surface_edges import CACHE, NAME, OUT, ROOT, bank, data, jobs, last, model, read, write

ORDER = [
    "39D2EB5D",
    "710BCF01",
    "15FDE136",
    "6B37E98B",
    "47B03A6B",
    "D439EEC7",
    "BBE487FF",
    "6B4F3E14",
    "BEB17CBA",
    "B6455A8E",
    "E4E996D0",
    "0359DD26",
]


def evidence(j, i, r, rgb, p):
    # Account for both the viewpoint of the aerial and the orientation of the
    # earlier wall. Left-to-right in the strip is left-to-right in the aerial.
    raw = data.raster(j[-1])
    z = model.old.detector.runs.wall.grid(rgb, data.G, raw, data.collected(j)[i]["origin"], 0.5)
    z, _ = model.old.detector.register(p, z, data.G)
    c, h = model.filters.strips(p, rgb, z, data.G, r)
    _, edge, drop, _ = model.filters.profile(c, h)
    reverse = r["part"][1][0] > r["part"][2][0]

    def matrix(a):
        x = a[::-1] if reverse else a
        return np.rint(x).clip(0, 255).astype("u1").tolist()

    return dict(
        native=matrix(c[0, :, 8:25]),
        colour=matrix(edge[0] * 255),
        laser=matrix(drop[0] * 160),
        reverse=reverse,
        join=matrix(c[3, :, 8:25]),
    )


def group(g, scores):
    first, second = run.inputs(g)
    plan = read(OUT / (g + ".json"))
    start = 0
    for j in jobs(g):
        parts = bank.load(j)
        size = len(parts)
        here = scores[start : start + size]
        start += size
        choose = [
            (i, r)
            for i, r in enumerate(here)
            if r["question"]
            or r["change"]
            or (g == NAME and (r["viable"] or r["after"]["false"]))
            or (g == "shelter" and r["index"] == 709)
            or (g == "sectionCheck" and r["index"] == 8)
        ]
        if not choose:
            continue
        items, near, folder = data.inputs(j)
        targets = read(ROOT / (j[1] + "-labels.json"))
        for i, s in choose:
            k = str(s["index"])
            uid = s["uid"]
            row = plan.get(k, {})
            a, t, opts = items[i], targets[i], parts[i]["parts"]
            if not uid == a["uid"] == t["uid"] == parts[i]["uid"]:
                raise ValueError("Wrong display record")
            p, ref = from_wkt(a["p"]), from_wkt(t["reference"])
            photo = folder / (uid + ".png")
            rgb = cv2.imread(str(photo))[:, :, ::-1].copy()
            old = run.previous(first, second, k)
            change = row.get("change")
            new = change or old
            q = row.get("query") or second.get(k, {}).get("query")
            if last.measure(p, ref, new, data.G, near[uid]) != s["after"]:
                raise ValueError("Score no longer matches drawing")
            audit = reason = None
            idx = None
            if not change and s["matches"]:
                idx = max(
                    s["matches"], key=lambda x: last.measure(p, ref, opts[x], data.G, [])["iou"]
                )
                audit = opts[idx]["part"]
                reason = (
                    "earlier review"
                    if row.get("deferred") or not row.get("checks")
                    else row["checks"][idx] or "score"
                )
            if g == "shelter" and s["index"] == 709:
                audit = opts[0]["part"]
                reason = row["checks"][0]
            if change or q:
                expected = old if s["action"] == "fitted eave" else change or q
                idx = next(
                    (n for n, part in enumerate(opts) if part["part"] == expected["part"]), idx
                )
            trace = evidence(j, i, opts[idx], rgb, p) if idx is not None else None
            yield dict(
                id=uid[3:11],
                group=g,
                kind=s["kind"],
                index=s["index"],
                tile=j[1],
                path=os.path.relpath(photo, OUT),
                size=list(rgb.shape[1::-1]),
                original=old["outline"] if old else list(p.exterior.coords),
                revised=new["outline"] if new else list(p.exterior.coords),
                ref=list(ref.exterior.coords),
                neighbours=[list(n.exterior.coords) for n in near[uid] if n.geom_type == "Polygon"],
                changed=bool(change),
                fresh=g == NAME,
                question=s["question"],
                query=q,
                audit=audit,
                check=reason,
                alternative=g == NAME and s["viable"] and not change,
                action=s["action"],
                detail=trace,
                before=s["before"],
                after=s["after"],
            )
    if start != len(scores):
        raise ValueError("Truncated group")


def prepare():
    run.verify()
    scores = read(CACHE / "scored.json")
    records = [r for g in run.GROUPS for r in group(g, [s for s in scores if s["group"] == g])]
    records.sort(key=lambda r: ORDER.index(r["id"]) if r["id"] in ORDER else 20)
    if len({(r["group"], r["index"]) for r in records}) != len(records):
        raise ValueError("Duplicate trial")
    print(len(records), Counter(r["check"] for r in records if r["alternative"]))
    write(CACHE / "viewer.json", records)


def build():
    rows = read(CACHE / "viewer.json")
    head = Path(__file__).with_name("attachment_review.html").read_text().split("</style>")[0]
    page = Path(__file__).with_name("surface_edges.html").read_text()
    report = read(OUT / "report.json")
    if report["stamp"] != last.digest(run.LOCK):
        raise ValueError("Stale scores")
    (OUT / "index.html").write_text(
        head.replace("Which roofs are attached?", "Lower roof edges")
        + page.replace("__ROWS__", json.dumps(rows, allow_nan=False)).replace(
            "__STATS__", json.dumps(report)
        )
    )


if __name__ == "__main__":
    prepare()
    build()

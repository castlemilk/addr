"""Produce a portable review from paired scored drawings without changing inference."""

import base64
import csv
import json
from pathlib import Path

import numpy as np
from shapely import from_wkt

from . import check_photo_alignment as photo
from .freeze_cover_spans import (
    GROUPS,
    LOCK,
    NAME,
    OUT,
    collect,
    data,
    jobs,
    model,
    old,
    raw,
    read,
    verify,
)
from .reserve_cover_spans import ROOT, digest

PRIORITY = [
    "DD972CD7",
    "274FF139",
    "07FF9604",
    "1093F790",
    "FE14C958",
    "E922FED9",
    "A1888B90",
    "A1D34843",
    "5998C6E7",
]
VIEWS = ["before", "gap", "combined", "review"]


def transects(p, rgb, args, q):
    z = model.search.grid(p, rgb, raw.G, args)
    points = np.asarray(q["part"])[:4]
    if z is None or points.shape != (4, 2):
        return
    length = np.linalg.norm(points[1] - points[0]) * raw.G
    if length < 0.25:
        return
    x = np.r_[
        [-1.10, -0.65, -0.35], np.linspace(0, length, 25), length + np.array([0.55, 0.90, 1.35])
    ]
    values = model.search.supports(z, points[None], raw.G)
    y = np.median(values[0], axis=0)
    if not np.isfinite(y).all():
        return
    return dict(
        x=x.round(3).tolist(),
        y=(y - np.median(y[-2:])).round(2).tolist(),
        length=round(float(length), 3),
        gap=round(float(model.search.separation(values)[0, 4]) * 17),
    )


def cases():
    checks = {(r["group"], r["index"]): (r, ref, hold) for r, _, ref, _, hold in photo.rows()}
    with (OUT / "scores.csv").open() as f:
        rows = {(r["group"], int(r["index"])): r for r in csv.DictReader(f)}
    for g in GROUPS:
        saved = read(OUT / (g + ".json"))
        index = 0
        for j in jobs(g):
            src, _, folder = data.inputs(j)
            labels = ROOT / (j[1] + "-labels.json")
            if digest(labels) != j[2][2]:
                raise ValueError("Different references")
            selected = {}
            for offset, (a, t, b) in enumerate(
                zip(src, read(labels), collect.load(j), strict=True)
            ):
                v = saved[index]
                r = rows[g, index]
                index += 1
                uid = a["uid"]
                if not uid == t["uid"] == b["uid"] == v["uid"] == r["uid"] or v["tile"] != j[1]:
                    raise ValueError("Incorrect pairing")
                altered = r["reviewAction"] != "keep" or r["combinedAction"] != "keep"
                if not (
                    altered or r["before_false"] == "True" or (g != NAME and r["kind"] == "level")
                ):
                    continue
                code = uid[3:11]
                p = from_wkt(a["p"])
                rgb = old.baseline.photo(a, folder)
                verified, survey_check, hold = checks[g, index - 1]
                if verified["uid"] != uid or verified["sha"] != a["sha"]:
                    raise ValueError("Optical check for different imagery")
                main = {"outline": list(p.exterior.coords)}
                prior = v["prior"] or main
                views = {}
                for m in VIEWS:
                    action = v["actions"][m]
                    q = main if action == "gap" else v[m] if action == "add" else prior
                    views[m] = dict(
                        photoCheck=verified["input"]
                        if action == "gap"
                        else (
                            verified["views"][m]
                            if m in verified["views"]
                            else verified["views"]["before"]
                        ),
                        outline=q["outline"],
                        part=q.get("part"),
                        action=action,
                        score=q.get("score"),
                        iou=float(r[m + "_iou"]),
                        miss=float(r[m + "_missingM2"]),
                        extra=float(r[m + "_excessM2"]),
                        recovered=r[m + "_recovered"] == "True",
                        false=r[m + "_false"] == "True",
                    )
                top = int(r["top"]) if r["top"] else None
                card = dict(
                    key=code + ("-control" if r["kind"] == "intact" else ""),
                    uid=code,
                    tile=j[1],
                    kind=r["kind"],
                    source=r["previousClass"],
                    surveyCheck=survey_check["status"],
                    hold=hold,
                    fresh=g == NAME,
                    block=r["reason"],
                    count=int(r["proposals"]),
                    matches=int(r["matches"]),
                    rank=int(r["rank"]),
                    top=b["options"][top]["part"] if top is not None else None,
                    topScore=v["scores"][top] if top is not None else None,
                    survey=list(from_wkt(t["reference"]).exterior.coords),
                    views=views,
                    photo=base64.b64encode((folder / (uid + ".png")).read_bytes()).decode(),
                    size=rgb.shape[:2][::-1],
                )
                if altered:
                    selected[offset] = card
                yield card
            if selected:
                for k, (_, p, rgb, args) in enumerate(raw.inputs(j)):
                    if k in selected:
                        card = selected[k]
                        q = next(
                            card["views"][m]
                            for m in ["review", "combined", "before"]
                            if card["views"][m]["part"]
                        )
                        card["profile"] = transects(p, rgb, args, q)
        if index != len(saved):
            raise ValueError("Incomplete review")


def build():
    verify()
    report = read(OUT / "results.json")
    if report["stamp"] != digest(LOCK):
        raise ValueError("Different experiment")
    items = list(cases())
    items.sort(
        key=lambda r: (
            PRIORITY.index(r["uid"]) if r["uid"] in PRIORITY else len(PRIORITY),
            r["views"]["review"]["action"] == "keep",
            r["uid"],
        )
    )
    if (
        len({r["key"] for r in items}) != len(items)
        or sum(r["source"] in ("missing", "wrong") for r in items) != 33
    ):
        raise ValueError("Incomplete cases")
    content = dict(cases=items, groups=report["groups"])
    page = Path(__file__).with_name("cover_spans.html").read_text()
    head = Path(__file__).with_name("cover_contact.html").read_text().split("</style>")[0]
    head = head.replace("Garage and patio roof review", "Garage and patio review · Garden gaps")
    text = head + page.replace(
        "__DATA__", json.dumps(content, separators=(",", ":"), allow_nan=False)
    )
    (OUT / "index.html").write_text(text)
    print(len(items), "roofs in the reader")


if __name__ == "__main__":
    build()

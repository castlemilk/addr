"""Render the side-by-side evidence queue using the same photos as the sealed assessment."""

import base64
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt

from . import check_photo_alignment as audit

OUT = audit.OUT
DD = "DD972CD7"


def review(outline, q):
    return dict(
        p=np.round(outline, 3).tolist(),
        state=q["status"],
        why=q["reason"],
        fix=q["proposal"],
        shift=q.get("shift"),
        side=q.get("correction"),
        edges=[[e["start"], e["end"]] for e in q["edges"] if e["mismatch"] or not e["supported"]],
        supported=[q.get(i, {}).get("sides", 0) for i in ("before", "after")],
        total=sum(e["length"] >= 1.35 for e in q["edges"]),
    )


def manual_comparison(row):
    # Colour edge trace recorded on the native window before the optical check.
    # Native top left corner is (2685444, 1265328). The comparison chip starts at
    # (2685433.75, 1265338.875), and integer chip coordinates indicate pixel centres.
    native = np.array([[95.25, 55.42], [49.21, 93.98], [147.44, 211.28], [193.48, 172.73]])
    trace = (native + [102.5, 108.75]) / 1.25 - 0.5
    target = Polygon(trace)
    scores = []
    for key in ("p", "fix"):
        q = Polygon(row[key])
        scores.append(
            dict(
                maxM=round(q.hausdorff_distance(target) * audit.G, 3),
                iou=round(q.intersection(target).area / q.union(target).area, 6),
            )
        )
    return dict(native=native.tolist(), trace=trace.tolist(), scores=scores)


def build():
    saved = {g: audit.read(audit.frozen.OUT / (g + ".json")) for g in audit.frozen.GROUPS}
    inputs = {
        j[1]: audit.read(audit.ROOT / (j[1] + "-inputs.json"))["items"]
        for j, _ in audit.sources()
    }
    where = {j[1]: n for j, n in audit.sources()}
    cases = []
    chips = audit.frozen.data.CHIPS
    marks = {r["uid"]: r for r in audit.read(OUT / "visual-checks.json")}
    challenge = audit.read(OUT / "challenge.json")
    if challenge["marks"] != audit.digest(OUT / "visual-checks.json") or challenge[
        "predictions"
    ] != audit.digest(OUT / "locked.json"):
        raise ValueError("Unpaired visual checks")
    comparisons = {v["uid"]: v.get("source") for v in challenge["results"]}
    controls = {}
    for r, s, ref, main, hold in audit.rows():
        short = r["uid"][3:11]
        v = saved[r["group"]][r["index"]]
        current = inputs[r["tile"]][r["index"] - where[r["tile"]]]
        if r["uid"] != current["uid"] or r["sha"] != current["sha"]:
            raise ValueError("Different capture")
        poly = list(from_wkt(current["p"]).exterior.coords)
        if s["kind"] == "intact":
            controls[r["uid"]] = review(poly, ref)
        base = controls[r["uid"]]
        modes = {"source": base}
        if main:
            modes["main"] = review(main["ring"], main["check"])
        for m in audit.MODES:
            a = v["actions"][m]
            q = None if a == "gap" else v[m] if a == "add" else v["prior"]
            detail = review(q["outline"] if q else poly, r["views"][m])
            modes[m] = dict(detail, iou=float(s[m + "_iou"]))
        modes["gap"] = modes["combined"] if v["actions"]["gap"] == "gap" else modes["before"]
        image = chips / (r["uid"] + ".png")
        rgb = cv2.imread(str(image))
        if rgb is None or hashlib.sha256(rgb[:, :, ::-1].tobytes()).hexdigest() != r["sha"]:
            raise ValueError(f"Missing or changed photo for {short}")
        h, w = rgb.shape[:2]
        src = os.path.relpath(image, OUT)
        case = dict(
            key=short + ("-control" if s["kind"] == "intact" else ""),
            id=short,
            img=src,
            dim=[w, h],
            m=modes,
            tile=r["tile"],
            site=r["site"].removesuffix("Outer"),
            kind=s["kind"],
            hold=hold,
        )
        if short == DD and s["kind"] == "intact":
            case["img"] = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
            comparison = manual_comparison(modes["main"])
            case["mark"] = dict(
                points=comparison["trace"],
                note="Earlier visual trace on the native aerial. The small lower side section is uncertain.",
            )
            case["example"] = comparison["scores"]
            audit.save(
                OUT / "example.json",
                dict(sha=r["sha"], uid=r["uid"], authority="visual estimate only", **comparison),
            )
        elif r["uid"] in marks:
            case["mark"] = marks[r["uid"]]
            case["visualCheck"] = comparisons[r["uid"]]
        cases.append(case)
    cases.sort(key=lambda c: (c["id"] != DD, c["m"]["combined"]["state"] != "offset", c["key"]))
    if len({c["key"] for c in cases}) != len(cases):
        raise ValueError("Duplicate link")
    html = Path(__file__).with_name("photo_alignment.html").read_text()
    (OUT / "index.html").write_text(
        html.replace("__CASES__", json.dumps(cases, separators=(",", ":"), allow_nan=False))
    )
    print(len(cases), "checks rendered")


if __name__ == "__main__":
    build()

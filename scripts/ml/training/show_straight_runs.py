"""Package unshifted paired aerials, final outlines and proposed straight runs for local review."""

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import shape

from . import replay_straight_runs as final
from . import run_straight_runs as run
from .fit_straight_runs import OLD, OUT, WORK, digest, measure, raster, read, src


def overlay(field, mat):
    a = cv2.invertAffineTransform(mat)
    contours = cv2.findContours(field.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    return [np.round(c.reshape(-1, 2) @ a[:, :2].T + a[:, 2], 2).tolist() for c in contours]


def geometry(p):
    return [np.round(ring, 3).tolist() for ring in [p[0], *p[1]]]


def asset(photo):
    path = Path(os.path.normpath(photo))
    with Image.open(path) as im:
        size = list(im.size)
    return dict(src=os.path.relpath(path, OUT), size=size)


def local():
    targets = read(final.scoring.DETAIL)
    pool = {r["code"]: (group, r) for group in ("edited", "accepted") for r in targets[group]}
    reg = read(run.REG)
    rows = read(final.PRED)
    drafts = {r["code"]: r["shapes"]["full"] for r in read(run.OUTPUT) if r["group"] == "local"}
    review = {
        int(n): r
        for n, r in zip(
            [250, 74, 247, 217, 224, 220, 236, 214], read(WORK / "reader.json"), strict=True
        )
    }
    for r, t in zip(rows, src.observations()["local"], strict=True):
        k = r["code"]
        group, score = pool.pop(k)
        n = score["number"]
        if t["code"] != k:
            raise ValueError("Pairing")
        data = asset(t["photo"]["path"])
        if n in review:
            with Image.open(t["photo"]["path"]) as im:
                if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != review[n]["sha"]:
                    raise ValueError("Blind input")
            data.update(blind=review[n]["note"] + " " + review[n]["uncertain"])
        a, b = [r["shapes"][key] for key in ("before", "after")]
        y = score["truth"]
        _, g, d = src.load_case(t)
        raw = d["field"][:, :, 0] > 0.5
        old = overlay(raw, d["matrix"])
        mark = src.source.poly(y)
        f = src.source.poly(drafts[k])
        trial = src.source.poly(r["preview"])
        zone = run.extent.capture(reg[k])
        data.update(
            n=n if n is not None else k,
            group=group,
            code=k,
            g=g,
            before=geometry(a),
            after=geometry(b),
            ref=geometry(y),
            fit=geometry(drafts[k]),
            maskFit=geometry(r["preview"]),
            retained=(src.source.poly(b) & mark).area / (src.source.poly(b) | mark).area,
            raw=old,
            rawCount=r["raw"],
            base=score["values"]["before"]["iou"],
            check=(f & mark).area / (f | mark).area,
            hidden=round((f - zone).area * g * g, 1),
            crop=geometry(src.source.dump(zone)),
            rawIoU=measure(raw, raster(mark, d)),
            fitIoU=measure(raster(trial, d), raster(mark, d)),
            alignment=reg[k]["status"],
            status=score["status"],
        )
        yield data


def layers():
    cases = read(OLD / "split.json")["rows"]
    labels = read(OLD / "annotations.json")["rows"]
    info = {r["code"]: r for r in read(final.scoring.DETAIL)["surfaces"]["intact"]}
    results = [r for r in read(run.OUTPUT) if r["group"] == "check"]
    for t, r in zip(src.observations()["check"], results, strict=True):
        if r["kind"] != "intact":
            continue
        k = r["code"]
        z = labels[k]
        data = asset(cases[z["source"]]["photo"])
        _, g, d = src.load_case(t)
        for i, name in enumerate(("full", "primary")):
            values = info[k][name]
            yield dict(
                **data,
                code=k,
                n=k,
                group=name,
                g=g,
                raw=overlay(d["field"][:, :, i] > 0.5, d["matrix"]),
                ref=geometry(src.source.dump(shape(z[name]))),
                fit=geometry(r["shapes"][name]),
                rawCount=values["raw"],
                rawIoU=values["before"],
                fitIoU=values["after"],
            )


def main():
    src.init()
    for path, h in read(final.SEAL).items():
        if digest(Path(path)) != h:
            raise ValueError(path)
    data = dict(local=list(local()), levels=list(layers()), summary=read(final.RET))
    if len(data["local"]) != 190 or len(data["levels"]) != 12:
        raise ValueError("Incomplete page")
    import csv

    with (OUT / "roofs.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "roof",
                "cohort",
                "prior_segments",
                "retained_segments",
                "proposal_segments",
                "prior_iou",
                "retained_iou",
                "proposal_iou",
                "raw_grid_iou",
                "straight_grid_iou",
                "alignment",
                "proposal_outside_capture_m2",
            ]
        )
        for r in data["local"]:
            w.writerow(
                [
                    r["n"],
                    r["group"],
                    *[len(r[k][0]) - 1 for k in ("before", "after", "fit")],
                    *[
                        r[k]
                        for k in (
                            "base",
                            "retained",
                            "check",
                            "rawIoU",
                            "fitIoU",
                            "alignment",
                            "hidden",
                        )
                    ],
                ]
            )
    source = Path(__file__).with_suffix(".html").read_text()
    page = source.replace(
        "__CASES__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    )
    (OUT / "index.html").write_text(page)
    for k in ("edited", "accepted"):
        rows = [r for r in data["local"] if r["group"] == k]
        for item in ["rawIoU", "fitIoU"]:
            print(k, item, np.mean([v[item] for v in rows]))
        print(
            "worst",
            sorted(
                [(round(r["fitIoU"] - r["rawIoU"], 3), r["n"]) for r in rows], key=lambda p: p[0]
            )[:3],
        )


if __name__ == "__main__":
    main()

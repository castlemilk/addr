"""Evaluate the revised check on unused tiles, including every proposal from the first pass."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from shapely import Polygon, from_wkt

from .. import roof_section_planes as model
from . import check_section_roles as first
from .check_section_roles import ROOT, bank, data, digest, measure, prior, read, summarise, write
from .reserve_section_check import NAME, OUT, active

GROUPS = (*first.GROUPS, NAME)
MODES = ("before", "sections", "planes")
COHORTS = {"new": [NAME], **first.COHORTS}


def jobs(g):
    with active(g):
        return bank.jobs(g)


def seal():
    return dict(
        first=digest(first.OUT / "locked.json"),
        runner=digest(Path(__file__)),
        rules=digest(Path(model.__file__)),
        inputs=[digest(bank.dest(j)) for j in jobs(NAME)],
        baseline=digest(prior.old.CACHE / (NAME + "-options.json")),
        allocated=digest(OUT / "allocation.json"),
        results={g: digest(OUT / (g + ".json")) for g in GROUPS},
    )


def draw(g, weights, threshold, base, seen):
    with active(g):
        batch = prior.old.data.load(g)
    first.check_split(batch, seen)
    if g == NAME:
        with patch.object(first, "NAME", g), active(g):
            source = first.baseline(batch, *base[1:])
    else:
        source = read(first.OUT / (g + ".json"))
    chosen = {}
    i = 0
    for job in jobs(g):
        fields = []
        todo = []
        grids = {}

        def grid(pos, r, job=job, grids=grids):
            if not grids:
                grids["terrain"] = data.raster(job[-1])
                grids["origins"] = data.collected(job)
            raw = grids["origins"][pos]
            rgb = cv2.imread(str(data.CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
            if raw["uid"] != r["uid"] or hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                raise ValueError("Different photo")
            return model.roles.previous.rank.runs.wall.grid(
                rgb, data.G, grids["terrain"], raw["origin"], 0.5
            )

        for pos, (r, obs) in enumerate(zip(data.load(job), bank.load(job), strict=True)):
            k = str(i)
            b = batch[i]
            i += 1
            uid = b["uid"]
            before = source.get(k, {})
            if (
                uid != r["uid"]
                or uid != before.get("uid", uid)
                or b["sha"] != r["sha"]
                or b["tile"] != job[1]
            ):
                raise ValueError("Wrong item")
            old = b["auto"] or before.get("final" if g == NAME else "before")
            if old:
                chosen[k] = dict(uid=uid, before=old, sections=old, planes=old)
                continue
            if not obs:
                continue
            p = from_wkt(b["p"])
            start = len(fields)
            fields.extend(
                model.roles.features(p, q, m, data.G)
                for q, m in zip(r["candidates"], obs, strict=True)
            )
            todo.append((pos, k, p, r, obs, before, slice(start, len(fields))))
        if not fields:
            continue
        pred = model.tree_predict(np.asarray(fields, "f4"), weights)
        for pos, k, p, r, obs, record, sl in todo:
            cover = record.get("separate", [])
            rows = r["candidates"]
            pair = (
                (None, None)
                if cover
                else model.roles.decide(p, data.G, rows, obs, pred[sl], threshold)
            )
            if g != NAME and json.loads(json.dumps(pair[0], allow_nan=False)) != record.get(
                "sections"
            ):
                raise ValueError(("First prediction changed", g, k))
            updated, question = model.refine(
                p,
                data.G,
                *pair,
                rows,
                obs,
                pred[sl],
                threshold,
                lambda pos=pos, r=r, grid=grid: grid(pos, r),
                cover,
            )
            if pair[0] or updated or question or cover:
                chosen[k] = dict(
                    uid=r["uid"],
                    before=None,
                    sections=pair[0],
                    planes=updated,
                    question=question,
                    separate=cover,
                )
    if i != len(batch):
        raise ValueError("Short batch")
    write(OUT / (g + ".json"), chosen)
    print(g, i, flush=True)


def freeze():
    if (OUT / "locked.json").exists():
        raise ValueError("Frozen run")
    first.verify()
    base, weights, threshold = model.roles.load()
    meta = read(first.OUT / "fit.json")
    seen = {k: set(meta[k]) for k in ("ids", "photos", "tiles")}
    for g in GROUPS:
        draw(g, weights, threshold, base, seen)
    write(OUT / "locked.json", seal())


def verify():
    first.verify()
    if read(OUT / "locked.json") != seal():
        raise ValueError("Evidence changed")


def evaluate(g):
    plan = read(OUT / (g + ".json"))
    prior_scores = read(bank.CACHE / (g + "-scored.json")) if g != NAME else None
    rows = []
    for job in jobs(g):
        label = ROOT / (job[1] + "-labels.json")
        if digest(label) != job[2][2]:
            raise ValueError("Changed reference")
        items, near, _ = data.inputs(job)
        for a, r, t in zip(items, data.load(job), read(label), strict=True):
            uid = r["uid"]
            idx = len(rows)
            d = plan.get(str(idx), {})
            if not uid == a["uid"] == t["uid"] == d.get("uid", uid):
                raise ValueError("Wrong target")
            p, ref = from_wkt(a["p"]), from_wkt(t["reference"])
            row = dict(
                group=g,
                index=idx,
                tile=job[1],
                kind=t["kind"],
                uid=uid,
                withNeighbours=bool(near[uid]),
                deferred=None,
                candidate=bool(r["candidates"]),
                viable=t["kind"] == "level"
                and any(measure(p, ref, q, data.G, [])["recovered"] for q in r["candidates"]),
                question=bool(d.get("question")),
            )
            for mode in MODES:
                q = d.get(mode)
                row[mode] = measure(p, ref, q, data.G, near[uid])
                if prior_scores and mode in first.MODES and row[mode] != prior_scores[idx][mode]:
                    raise ValueError("Baseline drift")
                if row[mode]["neighbour"]:
                    raise ValueError("Crossed neighbour")
                if q and q.get("source") in ("section context", "section plane"):
                    if (
                        d["before"]
                        or not q["review"]
                        or q["confirmed"]
                        or q["level"] != "unverified"
                        or any(Polygon(q["part"]).distance(b) * data.G <= 1.25 for b in near[uid])
                    ):
                        raise ValueError("Unsafe attachment")
            if row["sections"] != row["planes"] or row["planes"] != row["before"]:
                print(
                    g,
                    idx,
                    uid[3:11],
                    (d["planes"] or {}).get("support"),
                    row["planes"]["false"],
                    *(round(row[k]["iou"] * 100, 2) for k in MODES),
                )
            rows.append(row)
    write(bank.CACHE / (g + "-planes.json"), rows)
    return rows


def score():
    verify()
    rows = [r for g in GROUPS for r in evaluate(g)]
    report = {
        "archivedLocal": read(first.OUT / "report.json")["localArchive"],
        "stamp": digest(OUT / "locked.json"),
    }
    for cohort, groups in COHORTS.items():
        subset = [r for r in rows if r["group"] in groups]
        e = {kind: summarise(subset, kind, MODES) for kind in ("level", "intact")}
        report[cohort] = e
        print(cohort, e["level"]["n"], e["intact"]["n"])
        for mode in MODES:
            s = e["level"][mode]
            s["noCandidate"] = sum(
                r["kind"] == "level" and not r["candidate"] and not r[mode]["recovered"]
                for r in subset
            )
            s["skipped"] = sum(r["viable"] and not r[mode]["recovered"] for r in subset)
            print(
                mode,
                s["misses"],
                s["false"],
                e["intact"][mode]["false"],
                round(100 * s["iou"], 3),
                round(s["matchedM2"], 2),
                round(s["excessM2"], 2),
                s["noCandidate"],
                s["skipped"],
            )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        cols = "group index tile uid kind candidate viable question".split()
        detail = [(m, k) for m in MODES for k in rows[0][m]]
        writer.writerow(cols + [m + "_" + k for m, k in detail])
        writer.writerows([r[k] for k in cols] + [r[m][k] for m, k in detail] for r in rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise ValueError("Pass freeze or score")

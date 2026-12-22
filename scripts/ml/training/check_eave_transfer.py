"""Separate new-town test and replay after reviewing the earlier single-wall misses."""

import csv
import hashlib
import sys
from pathlib import Path

import cv2
from shapely import Polygon, from_wkt

from .. import roof_eave_material as model
from . import check_eave_runs as first
from .check_eave_runs import CACHE, ROOT, data, digest, measure, old, read, summarise, write
from .reserve_eave_transfer import NAME, OUT, active

GROUPS = (*first.GROUPS, NAME)
COHORTS = {
    "transfer": [NAME],
    "first": first.NEW,
    "last": ["shelter"],
    "development": ["covers"],
    "older": ["veranda"],
    "archive": ["abut", "offset"],
}
MODES = ["before", "extension", "final"]


def seal():
    with active(NAME):
        return dict(
            first=digest(first.OUT / "locked.json"),
            material=digest(Path(model.__file__)),
            runner=digest(Path(__file__)),
            fresh=[digest(data.path(j)) for j in data.jobs(NAME)],
            base=digest(old.CACHE / (NAME + "-options.json")),
            results={g: digest(OUT / (g + ".json")) for g in GROUPS},
        )


def freeze():
    if (OUT / "locked.json").exists():
        raise ValueError("Predictions locked")
    first.verify()
    spec = read(first.OUT / "fit.json")
    _, weights, threshold = model.rank.load()
    seen = {k: set(spec[k]) for k in ("tiles", "ids", "photos")}
    rule = old.policy.rule()
    for g in GROUPS:
        with active(g):
            batch = old.data.load(g)
            jobs = data.jobs(g)
        for k, f in [("tiles", "tile"), ("ids", "uid"), ("photos", "sha")]:
            current = set(r[f] for r in batch)
            if current & seen[k]:
                raise ValueError((g, k))
            seen[k].update(current)
        orig = read(first.OUT / (g + ".json")) if g != NAME else {}
        i = 0
        choices = {}
        for job in jobs:
            x, ij = old.inputs.load(job)
            for pos, r in enumerate(data.load(job)):
                k = str(i)
                b = batch[i]
                i += 1
                if b["uid"] != r["uid"] or b["sha"] != r["sha"] or b["tile"] != job[1]:
                    raise ValueError(k)
                if b["auto"]:
                    continue
                p = from_wkt(b["p"])
                loc = ij[:, 0] == pos
                base, separate = old.model.select(
                    p,
                    0.125,
                    b["baseline"],
                    b["offers"],
                    dict(zip(ij[loc, 1], x[loc], strict=True)),
                    rule,
                )
                rows = model.rank.classify(p, r["candidates"], 0.125, weights)
                ext = model.rank.continuation(p, rows, threshold, base, separate) or base
                if g != NAME and bool(ext) != bool(orig.get(k, {}).get("eave")):
                    raise ValueError("Earlier draft changed")
                final = ext
                if any(t["score"] >= threshold for t in rows):
                    rgb = cv2.imread(str(data.CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
                    if hashlib.sha256(rgb.tobytes()).hexdigest() != b["sha"]:
                        raise ValueError("Wrong photo")
                    final = model.select(p, rgb, 0.125, rows, threshold, base, separate) or base
                if base or final or separate:
                    choices[k] = dict(
                        uid=r["uid"], before=base, extension=ext, final=final, separate=separate
                    )
        assert i == len(batch)
        write(OUT / (g + ".json"), choices)
        print(g, i, flush=True)
    write(OUT / "locked.json", seal())


def verify():
    first.verify()
    if read(OUT / "locked.json") != seal():
        raise ValueError("Changed sources")


def score_group(g):
    previous = read(CACHE / (g + "-scored.json")) if g != NAME else None
    proposals = read(OUT / (g + ".json"))
    with active(g):
        batch = old.data.load(g)
        jobs = data.jobs(g)
    rows = []
    for job in jobs:
        f = ROOT / (job[1] + "-labels.json")
        if digest(f) != job[2][2]:
            raise ValueError(job[1])
        items, near, _ = data.inputs(job)
        for r, a, t in zip(data.load(job), items, read(f), strict=True):
            i = len(rows)
            b = batch[i]
            k = str(i)
            draft = proposals.get(k, {})
            uid = r["uid"]
            if not uid == a["uid"] == t["uid"] == draft.get("uid", uid) == b["uid"]:
                raise ValueError(k)
            p, ref = from_wkt(a["p"]), from_wkt(t["reference"])
            out = dict(
                index=i,
                uid=uid,
                group=g,
                tile=job[1],
                kind=t["kind"],
                candidate=bool(r["candidates"]),
                withNeighbours=bool(near[uid]),
                deferred=b["action"],
            )
            out["viable"] = bool(
                t["kind"] == "level"
                and any(measure(p, ref, q, 0.125, [])["recovered"] for q in r["candidates"])
            )
            for key in MODES:
                q = b["auto"] or draft.get(key)
                if q and q.get("source") == "continuous eave":
                    if (
                        b["auto"]
                        or not q["review"]
                        or q["level"] != "unverified"
                        or any(Polygon(q["part"]).distance(o) * 0.125 <= 1.25 for o in near[uid])
                    ):
                        raise ValueError("Invalid join")
                out[key] = measure(p, ref, q, 0.125, near[uid])
                if out[key]["neighbour"]:
                    raise ValueError("Neighbour")
            if previous and (
                previous[i]["before"] != out["before"] or previous[i]["eave"] != out["extension"]
            ):
                raise ValueError("Prior results changed")
            if out["final"] != out["before"]:
                print(
                    g,
                    i,
                    uid[3:11],
                    draft["final"]["support"],
                    out["final"]["false"],
                    *[round(out[key]["iou"] * 100, 3) for key in MODES],
                )
            rows.append(out)
    assert len(batch) == len(rows)
    write(CACHE / (g + "-final.json"), rows)
    return rows


def score():
    verify()
    rows = [r for g in GROUPS for r in score_group(g)]
    report = dict(local=read(first.OUT / "report.json")["local"], stamp=digest(OUT / "locked.json"))
    for cohort, groups in COHORTS.items():
        sel = [r for r in rows if r["group"] in groups]
        report[cohort] = entry = {k: summarise(sel, k, MODES) for k in ["level", "intact"]}
        entry["skipped"] = sum(r["viable"] and not r["final"]["recovered"] for r in sel)
        print(cohort, entry["level"]["n"], entry["intact"]["n"], entry["skipped"])
        for key in ["before", "final"]:
            s = entry["level"][key]
            print(
                key,
                s["misses"],
                s["false"],
                entry["intact"][key]["false"],
                round(s["iou"] * 100, 4),
                round(s["matchedM2"], 2),
                round(s["excessM2"], 2),
            )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        cols = "group index tile uid kind candidate viable".split()
        detail = [(m, k) for m in MODES for k in rows[0][m]]
        writer.writerow(cols + [m + "_" + k for m, k in detail])
        writer.writerows([[r[k] for k in cols] + [r[m][k] for m, k in detail] for r in rows])


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise ValueError("Pass freeze or score")

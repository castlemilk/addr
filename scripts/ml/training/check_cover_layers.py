"""Compare layered review with both the prior shortlist and the rejected first trial."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

from shapely import Polygon, from_wkt

from .. import roof_cover_layers as model
from . import calibrate_cover_roles as policy
from . import freeze_cover_roles as first
from . import prepare_cover_roles as inputs
from .reserve_contact_check import ROOT, digest, read, write
from .reserve_cover_roofs import CACHE
from .reserve_shelter_check import NAME, OUT, active, data
from .score_lower_sections import measure, summarise

GROUPS = (*first.GROUPS, NAME)
MODES = ("previous", "roles", "layers")


def seal():
    return dict(
        module=digest(Path(model.__file__)),
        experiment=digest(Path(__file__)),
        prior=digest(first.OUT / "locked.json"),
        sites=digest(OUT / "allocation.json"),
        evidence=[digest(CACHE / (g + "-options.json")) for g in GROUPS],
    )


def draw(g):
    rows = data.load(g)
    fixed = read(first.OUT / (g + ".json")) if g != NAME else None
    rule = policy.rule()
    index = 0
    out = {}
    for job, items, _near in data.frames(g):
        x, ij = inputs.load(job)
        for i, a in enumerate(items):
            r = rows[index]
            k = str(index)
            index += 1
            if a["uid"] != r["uid"] or a["sha"] != r["sha"] or a["p"] != r["p"]:
                raise ValueError(k)
            if r["auto"] or not (r["offers"] or r["baseline"]):
                continue
            p = from_wkt(r["p"])
            v = policy.variants(p, r["baseline"], r["offers"], rule)
            if fixed is not None:
                for key in first.MODES:
                    if json.loads(json.dumps(v[key], allow_nan=False)) != fixed.get(k, {}).get(key):
                        raise ValueError(("Earlier decisions changed", g, k, key))
            loc = ij[:, 0] == i
            mat = dict(zip(ij[loc, 1], x[loc], strict=True))
            merged, separate = model.select(p, 0.125, r["baseline"], r["offers"], mat, rule)
            if any(v.values()) or merged or separate:
                out[k] = dict(uid=r["uid"], **v, layers=merged, separate=separate)
    assert index == len(rows)
    path = OUT / (g + ".json")
    write(path, out)
    return digest(path)


def freeze():
    if (OUT / "locked.json").exists():
        raise ValueError("Frozen test")
    first.check()
    groups = {}
    known = set()
    photos = set()
    tiles = set()
    for g in GROUPS:
        with active() if g == NAME else nullcontext():
            rows = data.load(g)
            if g == NAME:
                if any(r["uid"] in known or r["tile"] in tiles or r["sha"] in photos for r in rows):
                    raise ValueError("Repeated sample")
            known.update(r["uid"] for r in rows)
            photos.update(r["sha"] for r in rows)
            tiles.update(r["tile"] for r in rows)
            groups[g] = draw(g)
    write(OUT / "locked.json", dict(**seal(), drawings=groups))


def check():
    first.check()
    lock = read(OUT / "locked.json")
    if lock != dict(**seal(), drawings={g: digest(OUT / (g + ".json")) for g in GROUPS}):
        raise ValueError("Drawings changed")


def judge(g):
    plans = read(OUT / (g + ".json"))
    previous = read(CACHE / (g + "-scores.json")) if g != NAME else None
    rows = data.load(g)
    scores = []
    for job, items, near in data.frames(g):
        file = ROOT / (job[1] + "-labels.json")
        if digest(file) != job[2][2]:
            raise ValueError("Changed references")
        for a, target in zip(items, read(file), strict=True):
            i = len(scores)
            r = rows[i]
            d = plans.get(str(i), {})
            uid = r["uid"]
            kind = target["kind"]
            if uid != a["uid"] or uid != target["uid"] or d.get("uid", uid) != uid:
                raise ValueError(uid)
            p, ref = from_wkt(a["p"]), from_wkt(target["reference"])
            m = dict(
                group=g,
                index=i,
                uid=uid,
                kind=kind,
                tile=r["tile"],
                id=uid[3:11] + ("-C" if kind == "intact" else ""),
                withNeighbours=bool(near[uid]),
                candidate=bool(r["offers"]),
                deferred=r["action"],
                separate=len(d.get("separate", [])),
            )
            for key in (*MODES, "untyped"):
                offer = d.get(key)
                if offer:
                    if r["auto"] or not offer["review"]:
                        raise ValueError("Overwrote prior")
                    for part in offer.get("parts", [offer]):
                        if any(
                            Polygon(part["part"]).distance(o) * 0.125 <= 1.25 for o in near[uid]
                        ):
                            raise ValueError("Unsafe proposal")
                m[key] = measure(p, ref, r["auto"] or offer, 0.125, near[uid])
                if m[key]["neighbour"]:
                    raise ValueError("Collision")
            if previous and any(previous[i][k] != m[k] for k in ["previous", "roles", "untyped"]):
                raise ValueError("Replay drift")
            m["before"] = m["previous"]
            scores.append(m)
    assert len(scores) == len(rows)
    write(CACHE / (g + "-layers.json"), scores)
    return scores


def score():
    check()
    all_rows = []
    for g in GROUPS:
        with active() if g == NAME else nullcontext():
            all_rows.extend(judge(g))
    report = dict(local=read(first.OUT / "report.json")["local"], lock=digest(OUT / "locked.json"))
    for k, cohorts in [
        ("confirmation", [NAME]),
        ("first", [first.NAME]),
        ("replay", ["veranda"]),
        ("earlier", ["abut", "offset"]),
    ]:
        rows = [r for r in all_rows if r["group"] in cohorts]
        stat = {t: summarise(rows, t, (*MODES, "untyped"), False) for t in ["level", "intact"]}
        stat.update(
            gains=sum(
                bool(r["layers"]["recovered"] and not r["previous"]["recovered"]) for r in rows
            ),
            losses=sum(
                bool(not r["layers"]["recovered"] and r["previous"]["recovered"]) for r in rows
            ),
            separate=sum(r["separate"] for r in rows),
        )
        report[k] = stat
        print(k, stat["level"]["n"], stat["intact"]["n"], "separate", stat["separate"])
        for mode in MODES:
            a = stat["level"][mode]
            b = stat["intact"][mode]
            print(
                mode,
                a["misses"],
                a["false"],
                b["false"],
                round(100 * a["iou"], 3),
                round(a["matchedM2"], 2),
                round(a["excessM2"], 2),
                round(b["excessM2"], 2),
            )
        for r in rows:
            if r["separate"] or r["previous"] != r["layers"]:
                print(
                    r["id"],
                    r["index"],
                    *[round(r[q]["iou"] * 100, 2) for q in MODES],
                    r["separate"],
                )
    write(OUT / "report.json", report)
    import csv

    with (OUT / "scores.csv").open("w") as fh:
        csvfile = csv.writer(fh)
        cols = ["group", "tile", "uid", "kind", "index", "separate"]
        other = [(m, k) for m in (*MODES, "untyped") for k in all_rows[0]["layers"]]
        csvfile.writerow(cols + [m + "_" + k for m, k in other])
        csvfile.writerows([[r[t] for t in cols] + [r[m][k] for m, k in other] for r in all_rows])


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise ValueError("Pass freeze or score")

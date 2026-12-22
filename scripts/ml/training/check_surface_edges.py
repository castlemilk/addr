"""Freeze live proposals for an unchanged control and the new edge checks before scoring."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
from shapely import Polygon, from_wkt

from .. import roof_surface_edges as model
from . import baseline_surface_edges as parent
from . import collect_surface_edges as images
from . import train_surface_edges as trainer
from .reserve_surface_edges import CACHE, NAME, OUT, ROOT, bank, data, jobs, last, read, write

GROUPS = (*last.GROUPS, NAME)
COHORTS = {"replay": last.TEST, "first": last.REPLAY, "archive": last.ARCHIVE, "fresh": (NAME,)}
LOCK = OUT / "locked.json"


def inputs(g):
    a, b = parent.pair(g)
    first = read(a)
    second = read(b)
    return first, second


def previous(first, second, k):
    return second.get(k, {}).get("draft") or first.get(k, {}).get("planes")


def stamp():
    return dict(
        previous=last.digest(last.LOCK),
        sources=[
            last.digest(Path(m.__file__))
            for m in (model, model.filters, trainer, parent, parent.alloc, images)
        ],
        driver=last.digest(Path(__file__)),
        fit=last.digest(OUT / "fit.json"),
        weights=last.digest(OUT / "contact.npz"),
        allocation=last.digest(OUT / "allocation.json"),
        inputs={
            g: [last.digest(x) for x in parent.pair(g)]
            + [last.digest(images.path(j)) for j in jobs(g)]
            for g in GROUPS
        },
        outputs={g: last.digest(OUT / (g + ".json")) for g in GROUPS},
    )


def verify():
    last.verify()
    if read(LOCK) != stamp():
        raise ValueError("Changed checkpoint")


def draw(g, models, seen):
    _, weights, settings = models
    threshold = settings["threshold"]
    first, second = inputs(g)
    ids = []
    decisions = {}
    for j in jobs(g):
        tile = bank.load(j)
        src, near, folder = data.inputs(j)
        obs = images.load(j)
        if not all(len(a["parts"]) == len(b) for a, b in zip(tile, obs, strict=True)):
            raise ValueError("Incomplete edge observations")
        rows = [
            pair
            for r, meas in zip(tile, obs, strict=True)
            for pair in zip(r["parts"], meas, strict=True)
        ]
        values = model.predict(rows, weights, settings["blend"])
        pos = 0
        raster = None
        for i, (r, a, photos) in enumerate(zip(tile, src, obs, strict=True)):
            k = str(len(ids))
            uid = a["uid"]
            if uid != r["uid"] or a["sha"] != r["sha"] or a["tile"] != j[1]:
                raise ValueError("Wrong building")
            ids.append(dict(uid=uid, tile=j[1], sha=r["sha"]))
            v = values[pos : pos + len(photos)]
            pos += len(photos)
            if not photos:
                continue
            parts = r["parts"]
            prior = previous(first, second, k)
            if second.get(k, {}).get("query"):
                continue
            change = model.revise(prior, parts, photos, v, threshold)
            query = None if (change or prior) else model.question(parts, photos, v, threshold)
            row = dict(
                uid=uid,
                values=v.tolist(),
                checks=[model.reason(*z) for z in zip(parts, photos, strict=True)],
            )
            decisions[k] = row
            if not change and not query:
                continue
            if raster is None:
                raster = data.raster(j[-1])
                profiles = data.collected(j)
            rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"] or profiles[i]["uid"] != uid:
                raise ValueError("Changed photo")
            # Verify every action through the actual inference path, including any
            # prior decisions which can take precedence over plausible new fits.
            action = (
                model.propose(
                    from_wkt(a["p"]),
                    rgb,
                    data.G,
                    models,
                    neighbours=near[uid],
                    surface=raster,
                    origin=profiles[i]["origin"],
                )
                or {}
            )
            live = action.get("footprintReview" if change else "sectionReview") or {}
            if not (live.get("revision") or live.get("source") == "filtered surface"):
                row["deferred"] = True
                continue
            if json.loads(json.dumps(live, allow_nan=False)) != (change or query) or action.get(
                "accepted"
            ):
                raise ValueError(("Changed live geometry", g, k, uid))
            row.update(change=change, query=query)
        if pos != len(values):
            raise ValueError("Missing prediction")
    last.base.first.check_split(ids, seen)
    write(OUT / (g + ".json"), decisions)
    print(
        g,
        len(ids),
        len(decisions),
        sum(bool(d.get("change")) for d in decisions.values()),
        sum(bool(d.get("query")) for d in decisions.values()),
        flush=True,
    )


def freeze():
    if LOCK.exists():
        raise ValueError("Already frozen")
    last.verify()
    ref = read(parent.DEST / "manifest.json")
    if ref != dict(
        checkpoint=last.digest(last.LOCK),
        baseline=last.digest(parent.BASE),
        predictions=last.digest(parent.PRED),
    ):
        raise ValueError("Baseline changed")
    models = model.load()
    fit = read(OUT / "fit.json")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    for g in GROUPS:
        draw(g, models, seen)
    write(LOCK, stamp())


def evaluate(g):
    first, second = inputs(g)
    after = read(OUT / (g + ".json"))
    original = read(bank.CACHE / (g + "-scored.json")) if g != NAME else None
    scores = []
    for j in jobs(g):
        src, near, _ = data.inputs(j)
        file = ROOT / (j[1] + "-labels.json")
        if last.digest(file) != j[2][2]:
            raise ValueError("Changed survey")
        for a, r, t in zip(src, bank.load(j), read(file), strict=True):
            uid = a["uid"]
            k = str(len(scores))
            if not (
                uid
                == t["uid"]
                == r["uid"]
                == after.get(k, {}).get("uid", uid)
                == second.get(k, {}).get("uid", uid)
                == first.get(k, {}).get("uid", uid)
            ):
                raise ValueError("Wrong reference")
            row = after.get(k, {})
            prior = previous(first, second, k)
            q = row.get("change")
            query = row.get("query")
            p = from_wkt(a["p"])
            truth = from_wkt(t["reference"])

            def measure(x, p=p, truth=truth, others=near[uid]):
                return last.measure(p, truth, x, data.G, others)

            old = measure(prior)
            new = measure(q or prior)
            if original is not None and old != original[int(k)]["after"]:
                raise ValueError("Different earlier model")
            if q and (
                q["confirmed"]
                or not q["review"]
                or any(Polygon(q["part"]).distance(n) * data.G <= 1.25 for n in near[uid])
            ):
                raise ValueError("Unsafe draft")
            if query and (q or prior or "outline" in query or query["confirmed"] or new != old):
                raise ValueError("Unassigned surface changed footprint")
            if old["neighbour"] or new["neighbour"]:
                raise ValueError("Intersects mapped building")
            missed = t["kind"] == "level" and not old["recovered"]
            matches = [i for i, x in enumerate(r["parts"]) if missed and measure(x)["recovered"]]
            decision = (q or {}).get("revision") or (query or {}).get("reason")
            scores.append(
                dict(
                    group=g,
                    index=int(k),
                    uid=uid,
                    tile=j[1],
                    kind=t["kind"],
                    withNeighbours=bool(near[uid]),
                    candidate=bool(r["parts"]),
                    viable=bool(matches),
                    matches=matches,
                    deferred=row.get("deferred"),
                    action=decision,
                    change=bool(q),
                    question=bool(query),
                    before=old,
                    after=new,
                )
            )
            if q:
                print(g, uid[3:11], decision, old["iou"], new["iou"], new["false"], flush=True)
    if original is not None and len(scores) != len(original):
        raise ValueError("Truncated evaluation")
    return scores


def score():
    verify()
    scores = [r for g in GROUPS for r in evaluate(g)]
    report = dict(stamp=last.digest(LOCK))
    for name, groups in COHORTS.items():
        rows = [r for r in scores if r["group"] in groups]
        value = {
            kind: last.summarise(rows, kind, ("before", "after")) for kind in ("level", "intact")
        }
        value.update(
            buildings=len({r["uid"] for r in rows}),
            tiles=len({r["tile"] for r in rows}),
            changes=sum(r["change"] for r in rows),
            questions=sum(r["question"] for r in rows),
            correctShapes=sum(r["viable"] for r in rows),
            released=sum(r["viable"] and r["after"]["recovered"] for r in rows),
        )
        report[name] = value
        print(
            name,
            value["changes"],
            value["questions"],
            value["level"]["after"],
            value["intact"]["after"]["false"],
        )
    write(OUT / "report.json", report)
    write(CACHE / "scored.json", scores)
    with (OUT / "scores.csv").open("w") as stream:
        w = csv.writer(stream)
        fields = [k for k in scores[0] if k not in ("before", "after")]
        keys = [(v, k) for v in ("before", "after") for k in scores[0][v]]
        w.writerow(fields + [v + "_" + k for v, k in keys])
        for r in scores:
            w.writerow([r[k] for k in fields] + [r[v][k] for v, k in keys])


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()

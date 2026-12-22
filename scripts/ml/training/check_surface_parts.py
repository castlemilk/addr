"""Register a single experiment, freeze both predictions and score after the lock."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from shapely import Polygon, from_wkt

from .. import roof_surface_parts as model
from . import collect_surface_parts as bank
from .collect_surface_parts import (
    ARCHIVE,
    OUT,
    PREVIOUS,
    REPLAY,
    TEST,
    data,
    digest,
    read,
    trial,
    write,
)
from .reserve_contact_check import ROOT
from .score_lower_sections import measure, summarise

base = PREVIOUS.trial
GROUPS = (*REPLAY, *ARCHIVE, *TEST)
COHORTS = {
    "replay": REPLAY,
    "archive": ARCHIVE,
    "edgeTiles": TEST[:1],
    "towns": TEST[1:],
    "unseen": TEST,
}
LOCK = OUT / "locked.json"


def path(g):
    if g in TEST:
        return OUT / ("baseline-" + g) / (g + ".json")
    return (PREVIOUS.OUT if g == PREVIOUS.NAME else base.OUT) / (g + ".json")


def baseline(g, models):
    if g not in TEST:
        raise ValueError("Unexpected group")
    if LOCK.exists():
        raise ValueError("Frozen predictions")
    parent, w, t = models
    folder = path(g).parent
    folder.mkdir(exist_ok=True)
    with (
        trial.active(g),
        patch.multiple(base, NAME=g, OUT=folder, active=trial.active, jobs=bank.jobs),
    ):
        source = read(base.first.OUT / "fit.json")
        seen = {k: set(source[k]) for k in ("ids", "photos", "tiles")}
        base.draw(g, w, t, parent, seen)


def seal():
    return dict(
        prior=digest(PREVIOUS.OUT / "locked.json"),
        model=digest(OUT / "selector.npz"),
        metadata=digest(OUT / "training.json"),
        policy=digest(Path(model.__file__)),
        components=digest(Path(model.detector.__file__)),
        trainer=digest(Path(__file__).with_name("train_surface_parts.py")),
        collector=digest(Path(bank.__file__)),
        heights={g: [j[-1].get("sha256") for j in bank.jobs(g)] for g in GROUPS},
        driver=digest(Path(__file__)),
        inputs={g: [digest(bank.path(j)) for j in bank.jobs(g)] for g in GROUPS},
        allocations=[digest(f / "allocation.json") for f in [OUT, trial.OUT]],
        baseline={g: digest(path(g)) for g in GROUPS},
        prediction={g: digest(OUT / (g + ".json")) for g in GROUPS},
    )


def draw(g, models, seen):
    _, w, t = models
    plan = read(path(g))
    output = {}
    ids = []
    for j in bank.jobs(g):
        rows = bank.load(j)
        items, near, folder = data.inputs(j)
        x = [model.features(q) for r in rows for q in r["parts"]]
        vs = model.tree_predict(np.array(x, "f4"), w) if x else []
        count = 0
        raster = None
        for pos, (r, a) in enumerate(zip(rows, items, strict=True)):
            k = str(len(ids))
            old = plan.get(k, {})
            uid = a["uid"]
            if not (
                r["uid"] == old.get("uid", uid) == uid
                and a["sha"] == r["sha"]
                and a["tile"] == j[1]
            ):
                raise ValueError("Photo mismatch")
            ids.append(dict(uid=uid, sha=a["sha"], tile=j[1]))
            parts = r["parts"]
            scores = vs[count : count + len(parts)]
            count += len(parts)
            if not parts or old.get("planes"):
                continue
            decision = dict(uid=uid, values=scores.tolist())
            output[k] = decision
            draft, query = model.review(parts, scores, t)
            if not draft and not query:
                continue
            # Use the live entry point to check every proposed action, including prior vetoes.
            if raster is None:
                raster = data.raster(j[-1])
                raw = data.collected(j)
            rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
            if raw[pos]["uid"] != uid or hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]:
                raise ValueError("Unregistered frame")
            out = (
                model.propose(
                    from_wkt(a["p"]),
                    rgb,
                    data.G,
                    models,
                    surface=raster,
                    origin=raw[pos]["origin"],
                    neighbours=near[uid],
                )
                or {}
            )
            live = out.get("footprintReview") or out.get("sectionReview")
            if not live or live.get("source") != "height component":
                decision["deferred"] = "earlier decision"
                continue
            expected = draft or query
            if json.loads(json.dumps(live, allow_nan=False)) != expected:
                raise ValueError(
                    (
                        "Live geometry mismatch",
                        g,
                        k,
                        uid,
                        {
                            field: (live.get(field), expected.get(field))
                            for field in live
                            if json.loads(json.dumps(live.get(field))) != expected.get(field)
                        },
                    )
                )
            decision.update(draft=draft, query=query)
        if count != len(vs):
            raise ValueError("Omitted surface")
    base.first.check_split(ids, seen)
    print(g, len(ids), len(output), flush=True)
    write(OUT / (g + ".json"), output)


def freeze():
    if LOCK.exists():
        raise ValueError("Already frozen")
    PREVIOUS.verify()
    models = model.load()
    fit = read(OUT / "training.json")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    for g in GROUPS:
        if g in TEST:
            baseline(g, models[0])
        draw(g, models, seen)
    write(LOCK, seal())


def verify():
    PREVIOUS.verify()
    if read(LOCK) != seal():
        raise ValueError("Changed experiment")


def evaluate(g):
    pred = read(OUT / (g + ".json"))
    prior = read(path(g))
    earlier = read(base.bank.CACHE / (g + "-planes.json")) if g not in TEST else None
    rows = []
    for j in bank.jobs(g):
        label = ROOT / (j[1] + "-labels.json")
        if digest(label) != j[2][2]:
            raise ValueError("Changed reference")
        src, near, _ = data.inputs(j)
        for a, t, r, b in zip(src, read(label), bank.load(j), data.load(j), strict=True):
            i = len(rows)
            key = str(i)
            uid = a["uid"]
            plan = pred.get(key, {})
            start = prior.get(key, {})
            if (
                not uid
                == r["uid"]
                == b["uid"]
                == t["uid"]
                == plan.get("uid", uid)
                == start.get("uid", uid)
            ):
                raise ValueError("Changed identity")
            p = from_wkt(a["p"])
            ref = from_wkt(t["reference"])
            old = start.get("planes")
            new = plan.get("draft")
            query = plan.get("query")
            before = measure(p, ref, old, data.G, near[uid])
            after = measure(p, ref, new or old, data.G, near[uid])
            if earlier and before != earlier[i]["planes"]:
                raise ValueError("Changed baseline")
            if after["neighbour"] or before["neighbour"]:
                raise ValueError("Crossed a mapped neighbour")
            if new and (
                old
                or not new["review"]
                or new["confirmed"]
                or any(Polygon(new["part"]).distance(n) * data.G <= 1.25 for n in near[uid])
            ):
                raise ValueError("Invalid footprint")
            if query and (new or "outline" in query or query["confirmed"]):
                raise ValueError("Invalid surface observation")
            missing = t["kind"] == "level" and not before["recovered"]
            matches = [
                k
                for k, q in enumerate(r["parts"])
                if missing and measure(p, ref, q, data.G, [])["recovered"]
            ]
            clear = [k for k in matches if r["parts"][k]["clearance"] in ("clear", "remote")]
            eligible = [k for k in clear if not model.reason(r["parts"][k])]
            row = dict(
                group=g,
                index=i,
                tile=j[1],
                uid=uid,
                kind=t["kind"],
                withNeighbours=bool(near[uid]),
                candidate=bool(b["candidates"]),
                viable=bool(matches),
                surfaces=len(r["parts"]),
                matches=matches,
                clear=bool(clear),
                eligible=bool(eligible),
                question=bool(query),
                deferred=plan.get("deferred"),
                reason=(new or {}).get("support") or (query or {}).get("reason"),
                before=before,
                after=after,
            )
            rows.append(row)
            if new:
                print(
                    g,
                    i,
                    uid[3:11],
                    t["kind"],
                    row["reason"],
                    after["false"],
                    *(round(s["iou"] * 100, 2) for s in (before, after)),
                    flush=True,
                )
    if earlier and len(earlier) != len(rows):
        raise ValueError("Incomplete group")
    write(bank.CACHE / (g + "-scored.json"), rows)
    return rows


def report(rows):
    d = {
        kind: summarise(rows, kind, ("before", "after"), count_viable=False)
        for kind in ("level", "intact")
    }
    for k in d:
        d[k]["questions"] = sum(r["kind"] == k and r["question"] for r in rows)
    gap = [
        r
        for r in rows
        if not r["candidate"] and r["kind"] == "level" and not r["before"]["recovered"]
    ]
    d["missingCandidate"] = dict(
        n=len(gap),
        detected=sum(bool(r["surfaces"]) for r in gap),
        matching=sum(r["viable"] for r in gap),
        clear=sum(r["clear"] for r in gap),
        eligible=sum(r["eligible"] for r in gap),
        recovered=sum(r["after"]["recovered"] for r in gap),
    )
    return d


def score():
    verify()
    rows = [r for g in GROUPS for r in evaluate(g)]
    result = dict(stamp=digest(LOCK))
    for name, groups in COHORTS.items():
        stats = report([r for r in rows if r["group"] in groups])
        result[name] = stats
        print(name, stats["level"]["n"], stats["intact"]["n"], stats["missingCandidate"])
        for mode in ("before", "after"):
            a = stats["level"][mode]
            print(
                mode,
                a["misses"],
                a["false"],
                stats["intact"][mode]["false"],
                round(100 * a["iou"], 3),
                round(a["matchedM2"], 2),
                round(a["excessM2"], 2),
            )
    write(OUT / "report.json", result)
    with (OUT / "scores.csv").open("w") as f:
        w = csv.writer(f)
        cols = [k for k in rows[0] if k not in ("before", "after")]
        pairs = [(k, col) for k in ("before", "after") for col in rows[0][k]]
        w.writerow(cols + [mode + "_" + col for mode, col in pairs])
        for row in rows:
            w.writerow([row[k] for k in cols] + [row[mode][col] for mode, col in pairs])


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()

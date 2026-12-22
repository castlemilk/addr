"""Read annotations for the first time in this run after locking the complete drawing."""

import csv
import io
import pickle
from collections import Counter, defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import judge_level_contours as judge
from . import offer_eave_context as offer
from . import predict_eave_context as pred
from .reserve_eave_context import INPUT, OUT, PREV, WORK, base, confirm, digest, read, seal

ITEMS = WORK / "scored.json"
STATS = OUT / "scores.json"
CSV = OUT / "roofs.csv"
REFERENCE = base.WORK / "retained.json"


def overlap(a, b):
    return round((a & b).area / (a | b).area, 7)


def nearest(t, g, shapes, options, order):
    # Independent upper bound only. Never feed the matched index back to inference.
    if not options:
        return None
    y = Polygon(*t)
    gaps = [y.hausdorff_distance(Polygon(*o["shape"])) * g for o in options]
    j = int(np.argmin(gaps))
    anygood = [k for k, a in enumerate(gaps) if round(a, 4) <= 0.35]
    k = next((a for a in order if a in anygood), None)
    if k is not None:
        j = k
    o = options[j]
    shapes["nearest"] = o["shape"]
    return dict(
        index=j,
        family=o["kind"],
        passing=len(anygood),
        eligible=sum(a in order for a in anygood),
        highest=None if k is None else order.index(k) + 1,
        veto=o["block"],
    )


def judge_results():
    lock = read(pred.LOCK)["files"]
    if lock != pred.signature():
        raise ValueError("Unlocked evaluation")
    confirm(lock)
    confirm(read(PREV)["files"])
    records = read(pred.PRED)
    rows = read(INPUT)["rows"]
    bank = pickle.loads(offer.CACHE.read_bytes())
    truth = read(REFERENCE)
    assert rows.keys() == records.keys() == bank.keys()
    sheet = {}
    groups = defaultdict(list)
    status = Counter()
    for k, r in rows.items():
        ref = truth[k]
        assert ref["drawings"]["final"] == r["start"]
        v = records[k]
        g = r["g"]
        options = bank[k]["offers"]
        peers = offer.others(rows, r)
        shapes = {"before": r["start"], **{tag: v[tag] for tag in v["picks"]}}
        nearest_info = None
        orig = ref["values"]["final"]
        if orig["maxM"] > 0.35:
            nearest_info = nearest(ref["truth"], g, shapes, options, v["ranking"])
        values = judge.score(shapes, ref["truth"], g, peers)
        assert all(values["before"][a] == orig[a] for a in ["iou", "maxM", "extra", "missing"])
        names = [a for a in values if a != "nearest"]
        groups[ref["group"]].append(dict(values={a: values[a] for a in names}))
        shift = np.asarray(v["alignment"]["shiftM"]) / g
        firstByBranch = {}
        for tag, attempt in v["top"].items():
            j = attempt["best"]
            if j is not None:
                y = Polygon(*ref["truth"])
                a = Polygon(*options[j]["shape"])
                firstByBranch[tag] = dict(
                    gap=round(y.hausdorff_distance(a) * g, 4), iou=overlap(y, a)
                )
        photo = None
        if ref.get("alt"):
            trace = Polygon(*ref["alt"])
            photo = {}
            for name, x in shapes.items():
                footprint = Polygon(*x)
                photo[name] = dict(
                    raw=overlap(footprint, trace),
                    registered=overlap(translate(footprint, *shift), trace),
                )
        if values["before"]["maxM"] <= 0.35:
            result = "kept" if values["final"]["maxM"] <= 0.35 else "lost"
        elif values["final"]["maxM"] <= 0.35:
            result = "recovered"
        elif not nearest_info or not nearest_info["passing"]:
            result = "no passing shape"
        elif nearest_info["highest"] is None:
            result = "blocked"
        elif nearest_info["highest"] == 1:
            result = "held"
        else:
            result = "ranked lower"
        status[result] += 1
        sheet[k] = dict(
            name=ref["title"],
            top=firstByBranch,
            group=ref["group"],
            result=result,
            values=values,
            photo=photo,
            near=nearest_info,
            family={
                tag: None if j is None else options[j]["kind"] for tag, j in v["picks"].items()
            },
            reference=ref["truth"],
            draft=shapes.get("nearest"),
            other=ref.get("alt"),
        )
    seal(ITEMS, sheet)
    stats = {k: judge.summarize(v) for k, v in groups.items()}
    photo = {}
    for cohort in groups:
        matched = [a["photo"] for a in sheet.values() if a["group"] == cohort and a["photo"]]
        photo[cohort] = {"n": len(matched)}
        for key in ("before", "final", "first"):
            a = np.array([[m[key][s] for s in ("raw", "registered")] for m in matched])
            photo[cohort][key] = dict(
                raw=round(float(a[:, 0].mean()), 6),
                registered=round(float(a[:, 1].mean()), 6),
                better=int((a[:, 1] > a[:, 0]).sum()),
                worse=int((a[:, 1] < a[:, 0]).sum()),
            )
    stream = io.StringIO()
    w = csv.writer(stream)
    w.writerow(
        [
            "id",
            "cohort",
            "outcome",
            "rank of a passing option",
            "action",
            "model",
            "earlier IoU",
            "trial IoU",
            "gap before m",
            "gap after m",
            "false addition",
            "false cut",
            "neighbour",
            "earlier missing m2",
            "trial missing m2",
            "earlier excess m2",
            "trial excess m2",
            "photo offset east m",
            "photo offset down m",
            "second surfaces",
            "possible covers",
            "review roofs",
        ]
    )
    for k, row in sheet.items():
        b = row["values"]["before"]
        a = row["values"]["final"]
        v = records[k]
        count = Counter(z["role"] for z in v["layers"])
        w.writerow(
            [
                k,
                row["group"],
                row["result"],
                (row["near"] or {}).get("highest"),
                v["reason"],
                v["model"],
                b["iou"],
                a["iou"],
                b["maxM"],
                a["maxM"],
                a["falseAdd"],
                a["falseCut"],
                a["contact"],
                b["missing"],
                a["missing"],
                b["extra"],
                a["extra"],
                *v["alignment"]["shiftM"],
                count["second surface"],
                count["possible cover"],
                count["nearby roof"],
            ]
        )
    if not CSV.exists():
        CSV.write_text(stream.getvalue())
    if CSV.read_bytes() != stream.getvalue().encode():
        raise ValueError("CSV changed")
    seal(
        STATS,
        dict(
            status=dict(status),
            scores=stats,
            appearance=photo,
            lock=digest(pred.LOCK),
            ledger=digest(ITEMS),
            csv=digest(CSV),
            reference=digest(REFERENCE),
            changed=[k for k, v in sheet.items() if v["values"]["final"]["changed"]],
        ),
    )
    for name in groups:
        print(name, stats[name]["final"])
    print(dict(status))


if __name__ == "__main__":
    judge_results()

"""Join labels only to frozen predictions. Raw photo-space review never changes the saved score."""

import os
from collections import defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import judge_eave_pairs as old
from .capture_landmark_eaves import verify
from .predict_landmark_eaves import BIND, OUT, PRED, WORK, digest, prev, read, seal


def check():
    verify()
    lock = read(BIND)
    if digest(PRED) != lock["predictions"]:
        raise ValueError("Predictions")
    for f, x in lock["files"].items():
        if digest(f) != x:
            raise ValueError(f)


def grade():
    check()
    data = {
        (r["code"], r["kind"]): r
        for r in read(WORK.parent / "eave-pairs/joined.json")["rows"]
        if r["kind"] != "transfer"
    }
    checks = {r["id"]: r for r in read(OUT / "checks.json")}
    sources = {r["id"]: r for r in read(OUT / "sources.json")}
    align = read(OUT / "registration.json")
    rows = []
    groups = defaultdict(list)
    shifts = []
    for record in read(PRED):
        k, t = record["code"], record["kind"]
        shapes = record["drawings"]
        if t == "new":
            z = checks.pop(k)
            src = sources[k]
            if src["role"] != "check" or digest(src["photo"]) != record["sha"]:
                raise ValueError(k)
            y = translate(Polygon(z["p"]), *src["crop"][:2])
            if not y.is_valid:
                raise ValueError(k)
            shapes["atlas"] = shapes["sam_pair"]
            record.update(
                id=k,
                group="new",
                title=k + " · Canberra",
                photo=os.path.relpath(src["photo"], OUT),
                note=z["note"],
                confidence=z["confidence"],
                targets=dict(new=old.grade(record, y)) if not y.is_empty else {},
            )
        else:
            r = data.pop((k, t))
            if record["sha"] != r["sha"] or shapes["before"] != r["drawings"]["before"]:
                raise ValueError(k)
            for tag in ["atlas", "joint", "colour", "final", "registered", "view"]:
                shapes[tag] = r["drawings"][tag]
            record.update(
                {
                    a: r[a]
                    for a in ["id", "title", "group", "photo", "link", "confidence", "note"]
                    if a in r
                }
            )
            rec = {}
            for name, target in r["targets"].items():
                if name not in [r["group"], r["group"] + "_review"]:
                    continue
                rec[name] = old.grade(record, prev.io.poly(target["truth"]))
                for tag in ["before", "joint", "final"]:
                    if rec[name]["values"][tag] != target["values"][tag]:
                        raise ValueError((k, tag))
            record.update(targets=rec)
            if t == "local":
                a = r["alignment"]
                lm = align.pop(k)
                weak = a["category"] == "Weak registration"
                record.update(weak=weak, landmarks=lm, category=a["category"])
                if weak:
                    groups["uncertain_" + r["group"]].append(rec[r["group"]])
                if weak and lm["state"] == "supported":
                    ref = prev.io.poly(a["saved"])
                    red = prev.io.poly(a["redraw"])
                    q = translate(ref, *lm["pixels"])
                    record["shifted"] = prev.io.dump(q)

                    def iou(poly, red=red):
                        return poly.intersection(red).area / poly.union(red).area

                    if weak:
                        shifts.append(
                            dict(
                                id=r["id"],
                                method=lm["method"],
                                before=iou(ref),
                                after=iou(q),
                                medianBefore=lm["priorError"],
                                medianAfter=lm["testError"],
                                metres=lm["metres"],
                            )
                        )
        for name, tgt in record["targets"].items():
            groups[name].append(tgt)
            if name == "new" and record["confidence"] == "high":
                groups["high"].append(tgt)
        rows.append(record)
    if checks or data or align:
        raise ValueError("Roster")
    metrics = {name: old.summary(group) for name, group in groups.items()}
    for k in ["edited", "accepted", "angles", "intact", "new"]:
        for key in ["before", "final", "fusion", "checked"]:
            if key not in metrics[k]:
                continue
            a = metrics[k][key]
            print(
                k,
                key,
                *[
                    a[u]
                    for u in (
                        "n",
                        "changed",
                        "misses",
                        "falseAdd",
                        "falseCut",
                        "iou",
                        "gained",
                        "lost",
                    )
                ],
            )
    print(
        "Matched",
        len(shifts),
        np.mean(
            [[z[k] for k in ["before", "after", "medianBefore", "medianAfter"]] for z in shifts],
            axis=0,
        ),
    )
    summary = dict(
        scores=metrics,
        shifts=shifts,
        predictions=digest(PRED),
        checks=digest(OUT / "checks.json"),
        landmarks=digest(OUT / "registration.json"),
    )
    seal(OUT / "comparison.json", summary)
    seal(WORK / "dashboard.json", dict(summary=summary, rows=rows))


if __name__ == "__main__":
    grade()

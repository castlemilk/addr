"""Join frozen predictions to independent readings and archived local references."""

from collections import Counter, defaultdict

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import freeze_eave_routing as run
from .reserve_eave_routing import CACHE, OUT, digest, old, read, save, verify

LIMIT = 0.35


def grade(p, q, truth, g):
    m = old.parent.judge.measure(q, truth, g)
    extra = q.difference(p)
    m["falseAdd"] = bool(
        extra.area * g * g > 0.01 and extra.intersection(truth).area < 0.65 * extra.area
    )
    missing = truth.difference(q.buffer(0.25 / g))
    m["substantial"] = any(
        piece.area * g * g >= 2 for piece in getattr(missing, "geoms", [missing])
    )
    return m


def pair(row, target):
    p = Polygon(row["p"])
    actions = row["actions"]
    values = {"input": grade(p, p, target, row["g"])}
    for k, a in actions.items():
        q = Polygon(a["proposal"]) if a["proposal"] else p
        values[k] = grade(p, q, target, row["g"])
    return dict(code=row["code"], values=values, reason=actions["route"]["reason"])


def summary(rows):
    if not rows:
        raise ValueError("No scored examples")
    d = {}
    for k in rows[0]["values"]:
        values = [r["values"][k] for r in rows]
        d[k] = dict(
            n=len(values),
            misses=sum(m["maxM"] > LIMIT for m in values),
            falseAdd=sum(m["falseAdd"] for m in values),
            substantial=sum(m["substantial"] for m in values),
            **{
                name: round(float(np.mean([m[name] for m in values])), 6)
                for name in ("maxM", "iou", "extra", "missing")
            },
        )
    return d


def paired(rows, baseline):
    out = {"won": [], "lost": [], "worse": [], "better": []}
    for r in rows:
        v = r["values"]
        a, b = v[baseline]["maxM"], v["route"]["maxM"]
        if a <= LIMIT < b:
            out["lost"].append(r["code"])
        if b <= LIMIT < a:
            out["won"].append(r["code"])
        if b > a:
            out["worse"].append(r["code"])
        if b < a:
            out["better"].append(r["code"])
    return out


def fresh_marks(rows):
    path = OUT / "independent.json"
    raw = read(path if path.exists() else CACHE / "independent.json")
    index = {r["code"]: r for r in raw}
    if len(index) != len(raw) or set(index) != {r["code"] for r in rows}:
        raise ValueError("Incomplete reader record")
    for r in rows:
        key = r["code"]
        m = index[key]
        rgb = old.base.photo(CACHE / "blind" / (key + ".png"), r["sha"])
        if m["sha"] != r["sha"] or not m["note"] or not m["uncertain"]:
            raise ValueError("Wrong photo")
        if m["confidence"] not in ("low", "medium", "high"):
            raise ValueError("Reader confidence")
        if m["points"]:
            xy = np.asarray(m["points"])
            if (
                xy.shape != (4, 2)
                or not np.isfinite(xy).all()
                or (xy < 0).any()
                or (xy >= rgb.shape[1::-1]).any()
                or not Polygon(xy).is_valid
            ):
                raise ValueError("Invalid perimeter")
    save(path, raw)
    return index


def local(rows, collection):
    source = run.local.FOLDER / "local-labels.json"
    refs = {r["id"]: r for r in read(source)}
    if len(refs) != 190 or set(refs) != {r["code"] for r in rows}:
        raise ValueError("Unexpected local cohort")
    for r in rows:
        ref = refs[r["code"]]
        if ref["photo"] != r["sha"]:
            raise ValueError("Different Vicmap source")
        p = Polygon(r["before"], r["holes"])
        target = translate(Polygon(ref["ring"], ref["holes"]), *r["origin"])
        a = r["action"]
        q = Polygon(a["proposal"]) if a["proposal"] else p
        collection["local_" + ref["group"]].append(
            dict(
                code=r["code"],
                reason=a["reason"],
                values={
                    "input": grade(p, p, target, r["g"]),
                    "route": grade(p, q, target, r["g"]),
                },
            )
        )
    return digest(source)


def samples(p, g, shape):
    yield "clean", 0, p
    for i, t in enumerate(np.arange(4) * np.pi / 2 + np.pi / 4):
        yield "diagonal", i, translate(p, 4 * np.cos(t) / g, 4 * np.sin(t) / g)
    box = run.engine.eaves.frame(p, g, shape)
    if box is None:
        return
    for i in range(4):
        yield "cut", i, run.engine.eaves.slide(box, g, i, -0.4)
        yield "grow", i, run.engine.eaves.slide(box, g, i, 0.4)


def stress(targets, groups):
    pack = old.base.weights()
    trained = old.training.load()
    trials = []
    for a, _p, rgb, z, near in run.sources():
        code = a["code"]
        if code not in targets:
            continue
        truth = targets[code]
        for kind, i, p in samples(truth, run.G, rgb.shape):
            actions = run.dev.trial(p, rgb, run.G, near, z, pack, trained)
            test = dict(
                code=f"{code}-{kind}-{i}", p=list(p.exterior.coords), g=run.G, actions=actions
            )
            groups[kind].append(pair(test, truth))
            trials.append(test)
    save(OUT / "stress.json", trials)


def main():
    cv2.setNumThreads(1)
    verify()
    if read(run.LOCK) != run.signature():
        raise ValueError("Different model or score")
    data = read(run.INPUT)
    marks = fresh_marks(data["fresh"])
    targets = {
        k: Polygon(r["points"])
        for k, r in marks.items()
        if r["points"] and r["confidence"] != "low"
    }
    groups = defaultdict(list)
    unscored = []
    for row in data["fresh"]:
        code = row["code"]
        if code not in targets:
            unscored.append(dict(code=code, move=row["actions"]["route"]["proposal"] is not None))
            continue
        groups["fresh"].append(pair(row, targets[code]))
    prior = {v["code"]: v for v in read(old.OUT / "independent.json")}
    controls = {r["uid"]: r for r in read(old.base.PRIOR / "visual-checks.json")}
    for row in data["archive"]:
        key = row["code"]
        mark = prior[key] if key in prior else controls[row["uid"]]
        if mark["sha"] != row["sha"]:
            raise ValueError("Wrong replay source")
        if mark["points"] and mark["confidence"] != "low":
            groups["replay" if key in prior else "protected"].append(
                pair(row, Polygon(mark["points"]))
            )
    local_sha = local(data["local"], groups)
    stress(targets, groups)
    totals = {k: summary(v) for k, v in groups.items()}
    for group, stats in totals.items():
        print(
            group,
            stats["input"]["n"],
            [(k, m["misses"], round(m["iou"], 4)) for k, m in stats.items()],
        )
    report = dict(
        lock=digest(run.LOCK),
        labels=digest(OUT / "independent.json"),
        localLabels=local_sha,
        stress=digest(OUT / "stress.json"),
        totals=totals,
        grouped=groups,
        unscored=unscored,
        confidence=dict(Counter(r["confidence"] for r in marks.values())),
        paired={
            k: {m: paired(v, m) for m in v[0]["values"] if m != "route"}
            for k, v in groups.items()
        },
    )
    save(OUT / "report.json", report)


if __name__ == "__main__":
    main()

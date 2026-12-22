"""Judge frozen, paired outlines. Raw submissions and simulated errors stay separate."""

from collections import defaultdict
from unittest.mock import patch

import numpy as np
from shapely import Polygon

from . import freeze_eave_alternatives as trial
from .prepare_eave_alternatives import CACHE, OUT, base, digest, parent, read, save

judge = parent.judge
MODES = ("input", *trial.MODES)


def stage(modes, truth, g, proposals):
    if modes["chosen"]["maxM"] <= 0.35:
        return "within"
    if modes["input"]["maxM"] <= 0.35:
        return "lost input"
    available = [Polygon(q["proposal"]) for q in proposals]
    if any(p.hausdorff_distance(truth) * g <= 0.35 for p in available):
        return "skipped fit"
    return "no fitting alternative"


def judge_case(v, truth, kind, code, index=0):
    data = judge.evaluate(v, truth, kind, code)
    data["index"] = index
    choices = [a for a in v["actions"].values() if a["proposal"]] + v.get("options", [])
    data["stage"] = stage(data["values"], truth, v["g"], choices)
    return data


def variants(p, g, extended):
    yield from ((i, kind, q) for i, (kind, q) in enumerate(judge.distort(p, g)))
    if not extended:
        return
    frame = trial.alt.edges.frame(p, g, (10000, 10000))
    if frame is None:
        return
    for j, scale in enumerate((0.40, 0.55, 0.70)):
        for side in range(4):
            for k, sign in enumerate((-1, 1)):
                yield (
                    13 + j * 8 + side * 2 + k,
                    ("short" if sign < 0 else "long"),
                    trial.alt.edges.slide(frame, g, side, sign * scale),
                )


def score():
    trial.verify()
    if read(trial.LOCK) != trial.signature():
        raise ValueError("Changed drawings or judgement")
    records = read(OUT / "predictions.json")
    trained = trial.training.load()
    pack = base.weights()
    if list(trial.fresh(trained, pack)) != records[:32]:
        raise ValueError("Fresh prediction drift")
    fresh_refs = OUT / "independent.json"
    marks = read(fresh_refs if fresh_refs.exists() else CACHE / "independent.json")
    keyed = {v["code"]: v for v in marks}
    if len(keyed) != len(marks) or set(keyed) != {r["code"] for r in records[:32]}:
        raise ValueError("Incomplete read")
    for r in records[:32]:
        a = keyed[r["code"]]
        if (
            r["sha"] != a["sha"]
            or not a["note"]
            or not a["uncertain"]
            or a["confidence"] not in ("low", "medium", "high")
        ):
            raise ValueError("Unbound read " + r["code"])
        if a["points"]:
            points = np.asarray(a["points"])
            h, w = base.photo(CACHE / "blind" / (r["code"] + ".png"), r["sha"]).shape[:2]
            if (
                points.shape != (4, 2)
                or not np.isfinite(points).all()
                or np.any(points < 0)
                or np.any(points >= [w, h])
                or not Polygon(points).is_valid
            ):
                raise ValueError("Unusable points " + r["code"])
    save(fresh_refs, marks)
    cases = defaultdict(list)
    ambiguous = []
    scopes = {}

    def inject(group, code, target, rgb, g, z, near, extra=False):
        for idx, kind, p in variants(target, g, extra):
            actions = trial.current(p, rgb, g, z, near, pack)
            modes, options = trial.options(p, rgb, g, near, actions, trained)
            sample = dict(p=p, g=g, actions=modes, options=options)
            item = judge_case(sample, target, kind, code, idx)
            if kind in ("short", "long", "cut", "outward"):
                item["edge"] = (idx - 13) % 8 // 2 if idx >= 13 else (idx - 1) // 3
            cases[group + "_" + kind].append(item)

    def source(group, code, ref, v):
        if v["sha"] != ref["sha"]:
            raise ValueError("Unpaired image")
        if not parent.reviewed(ref):
            ambiguous.append([group, code])
            return
        target = Polygon(ref["points"])
        cases[group + "_source"].append(judge_case(v, target, "source", code))
        return target

    fresh = {v["code"]: v for v in records[:32]}
    for a, p, rgb, z, near in trial.sample.sources():
        code = a["code"]
        v = fresh[code]
        target = source(v["group"], code, keyed[code], v)
        if target is None:
            continue
        scopes[code] = parent.review.scope(p, near, v["g"], target)
        inject("fresh", code, target, rgb, v["g"], z, near, True)
    prev = {(v["group"], v["code"]): v for v in records if v["group"] in ("first", "confirm")}
    for group, folder in [("first", parent.FIRST), ("confirm", parent.OUT)]:
        refs = {r["code"]: r for r in read(folder / "blind-read.json")}
        for a, _, rgb, z, near in parent.capture(group == "confirm"):
            v = prev[group, a["code"]]
            target = source(group, v["code"], refs[v["code"]], v)
            if target is not None:
                inject(group, v["code"], target, rgb, v["g"], z, near)

    def archive(uid, layer="drawing"):
        (row,) = (v for v in records if v["uid"] == uid and v.get("layer") == layer)
        return row

    stress_marks = {v["code"]: v for v in read(parent.FIRST / "stress-read.json")}
    for d in read(parent.FIRST / "disputes.json"):
        source("disputes", d["code"], stress_marks[d["code"]], archive(d["uid"]))
    checks = read(base.PRIOR / "visual-checks.json")
    controls = []
    for r, rgb, z in judge.old_pixels(checks):
        v = archive(r["uid"])
        code = v["uid"][3:11]
        target = source("archive", code, r, v)
        if target is None:
            continue
        inject("archive", code, target, rgb, v["g"], z, [])
        if code in ("05F22041", "42EA298D", "6B72A286"):
            controls.append(
                trial.record(
                    v["uid"],
                    "intact",
                    code,
                    target,
                    rgb,
                    v["g"],
                    [],
                    trial.current(target, rgb, v["g"], z, [], pack),
                    trained,
                    site=v["site"],
                )
            )
    dd = read(base.PRIOR / "example.json")
    cases["main_source"].append(
        judge_case(archive(dd["uid"], "main"), Polygon(dd["trace"]), "source", "DD972CD7")
    )
    with patch.object(judge, "MODES", MODES):
        groups = {k: judge.summarize(v) for k, v in cases.items()}
    save(OUT / "controls.json", controls)
    save(
        OUT / "report.json",
        dict(
            lock=digest(trial.LOCK),
            labels=digest(fresh_refs),
            cases=cases,
            groups=groups,
            ambiguous=ambiguous,
            scope=scopes,
            controls=digest(OUT / "controls.json"),
        ),
    )
    for k, v in groups.items():
        print(
            k,
            v["input"]["n"],
            [v[m]["within"] for m in MODES],
            [round(v[m]["iou"], 4) for m in MODES],
            flush=True,
        )


if __name__ == "__main__":
    score()

"""Independent follow-up. Freeze whole-shift decisions before checking the second read."""

import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely import Polygon, from_wkb

from .. import roof_eave_displacement as review
from . import freeze_eave_evidence as base
from . import score_eave_evidence as judge
from .reserve_eave_evidence import CACHE as TEMP
from .reserve_eave_evidence import OUT as FIRST
from .reserve_eave_evidence import ROOT, audit, digest, read, save

OUT = FIRST / "confirm"
CACHE = TEMP / "confirm"
LOCK = OUT / "locked.json"
TOWNS = ("Wohlen", "Wil", "Bulle", "Sursee")
PIN = "29ba4ba0e0deb7d97a93735de65e356eac4f75cd4d9464e905713a72e3255522"


def sources():
    return dict(
        parent=digest(base.LOCK),
        driver=digest(Path(__file__)),
        route=digest(Path(review.__file__)),
        allocation=digest(OUT / "allocation.json"),
        drawings=digest(OUT / "predictions.json"),
    )


def capture(second):
    if second:
        with patch.multiple(base, OUT=OUT, CACHE=CACHE):
            yield from base.fresh()
    else:
        yield from base.fresh()


def route(p, rgb, g, near, actions):
    q = review.decide(p, rgb, g, near, actions)
    if q["proposal"]:
        poly = Polygon(q["proposal"])
        if not poly.is_valid or any(
            poly.difference(p).intersection(b).area * g * g > 0.01 for b in near
        ):
            raise ValueError("Unsafe move")
    return dict(actions, review=q)


def archive():
    n = None
    last = None
    for v in read(FIRST / "predictions.json")["archive"]:
        if v["tile"] != last:
            last = v["tile"]
            n = read(ROOT / (last + "-inputs.json"))["neighbours"]
        near = [from_wkb(s) for uid, s in n[v["uid"]] if uid != v["uid"]]
        yield v, near


def freeze():
    if LOCK.exists():
        raise ValueError("Sealed confirmation")
    fit, _ = base.cal.load()
    used = [*fit["fit"], *fit["validation"], *read(FIRST / "allocation.json")["items"]]
    new = read(OUT / "allocation.json")["items"]
    past = read(audit.OUT / "checks.json")
    for key in ("sha", "uid", "tile"):
        if {r[key] for r in new} & {r[key] for r in [*used, *past]}:
            raise ValueError("Overlapping " + key)
    pack = base.weights()
    records = []
    for group in ["first", "confirm"]:
        for a, p, rgb, z, near in capture(group == "confirm"):
            g = base.reserve.G
            actions = base.run(p, rgb, g, z, near, pack)
            records.append(
                dict(
                    group=group,
                    uid=a["uid"],
                    code=a["code"],
                    sha=a["sha"],
                    g=g,
                    p=np.array(p.exterior.coords).tolist(),
                    actions=route(p, rgb, g, near, actions),
                )
            )
    for v, near in archive():
        rgb = base.photo(audit.frozen.data.CHIPS / (v["uid"] + ".png"), v["sha"])
        v["actions"] = route(Polygon(v["p"]), rgb, v["g"], near, v["actions"])
        records.append(v)
    save(OUT / "predictions.json", records)
    save(LOCK, sources())
    print(len(records), "locked", digest(LOCK))


def reviewed(ref):
    pts = ref["points"]
    return len(pts) == 4 and ref["confidence"] != "low" and Polygon(pts).is_valid


def score():
    if sources() != read(LOCK):
        raise ValueError("Changed confirmation")
    rows = read(OUT / "predictions.json")
    pack = base.weights()
    cases = defaultdict(list)
    scopes = {}
    index = {}
    for v in rows:
        index.setdefault((v["group"], v["uid"], v.get("layer")), v)

    def inject(group, code, p, rgb, z, g, near):
        for i, (kind, q) in enumerate(judge.distort(p, g)):
            act = route(q, rgb, g, near, base.run(q, rgb, g, z, near, pack))
            item = judge.evaluate(dict(p=q, g=g, actions=act), p, kind, code)
            cases[group + "_" + kind].append(dict(item, index=i))

    with patch.multiple(judge, OUT=OUT, CACHE=CACHE):
        more = judge.marks("blind", read(OUT / "allocation.json")["items"])
    previous = {r["code"]: r for r in read(FIRST / "blind-read.json")}
    for group, refs in [("first", previous), ("confirm", more)]:
        for a, p, rgb, z, near in capture(group == "confirm"):
            v = index[group, a["uid"], None]
            pre = route(p, rgb, v["g"], near, base.run(p, rgb, v["g"], z, near, pack))
            if pre != v["actions"]:
                raise ValueError("Changed proposals")
            ref = refs[a["code"]]
            if ref["sha"] != v["sha"]:
                raise ValueError("Frame mismatch")
            if not reviewed(ref):
                continue
            target = Polygon(ref["points"])
            scopes[group + a["code"]] = review.scope(p, near, v["g"], target)
            cases[group + "_source"].append(judge.evaluate(v, target, "source", a["code"]))
            inject(group, a["code"], target, rgb, z, v["g"], near)
    oldrefs = read(base.PRIOR / "visual-checks.json")
    for r, rgb, z in judge.old_pixels(oldrefs):
        if r["points"]:
            inject("replay", r["uid"][3:11], Polygon(r["points"]), rgb, z, audit.G, [])
    ids = {r["uid"]: r["code"] for r in read(FIRST / "disputes.json")}
    stress = {r["code"]: r for r in read(FIRST / "stress-read.json")}
    for source, near in archive():
        if source["layer"] != "drawing" or source["uid"] not in ids:
            continue
        v = index[source["group"], source["uid"], "drawing"]
        code = ids.pop(source["uid"])
        ref = stress[code]
        if ref["sha"] != v["sha"]:
            raise ValueError("Wrong read")
        if reviewed(ref):
            target = Polygon(ref["points"])
            scopes[code] = review.scope(Polygon(v["p"]), near, v["g"], target)
            observation = judge.evaluate(v, target, "source", code)
            cases["disputes_source"].append(observation)
            if not scopes[code]["scopeReview"]:
                cases["same_scope"].append(observation)
    if ids:
        raise ValueError("Missing warnings")
    with patch.object(judge, "MODES", (*judge.MODES, "review")):
        summaries = {k: judge.summarize(v) for k, v in cases.items()}
    result = dict(
        lock=digest(LOCK),
        marks=[
            digest(f)
            for f in (
                OUT / "blind-read.json",
                FIRST / "blind-read.json",
                FIRST / "stress-read.json",
                base.PRIOR / "visual-checks.json",
            )
        ],
        groups=summaries,
        scopes=scopes,
        cases=cases,
    )
    save(OUT / "report.json", result)
    for key, values in summaries.items():
        print(
            key,
            values["input"]["n"],
            [
                (m, values[m]["within"], values[m]["worse"], round(values[m]["iou"], 4))
                for m in ["parent", "combined", "review"]
            ],
        )


if __name__ == "__main__":
    if digest(base.LOCK) != PIN:
        raise ValueError("Wrong predecessor")
    base.verify()
    if sys.argv[1:] == ["reserve"]:
        with patch.multiple(base.reserve, TEST=TOWNS, CACHE=CACHE, OUT=OUT):
            base.reserve.reserve()
    elif sys.argv[1:] == ["freeze"]:
        freeze()
    elif len(sys.argv) == 1:
        score()
    else:
        raise SystemExit("Use reserve, freeze or no arguments for replay")

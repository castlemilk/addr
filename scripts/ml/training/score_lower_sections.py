"""Re-use the exact footprint scoring rule and measure encroachment separately."""

from pathlib import Path

import numpy as np
from shapely import from_wkt
from shapely.geometry import Polygon

from . import replay_lower_sections as replay
from .collect_lower_sections import (
    GROUPS,
    OUT,
    PREVIOUS,
    SOURCE,
    WORK,
    digest,
    labels,
    load,
    read,
    write,
)
from .lower_section_neighbours import exclusions


def measure(p, truth, pick, g, others):
    q = Polygon(pick["outline"]) if pick else p
    if not q.is_valid or p.difference(q).area > 1e-5:
        raise ValueError("Cut into a protected roof")
    miss = truth.difference(p)
    added = q.difference(p)
    hit = miss.intersection(added).area
    wrong = bool(added.area > 1e-7 and hit < 0.65 * added.area)
    return dict(
        changed=bool(pick),
        iou=q.intersection(truth).area / q.union(truth).area,
        recovered=bool(hit and hit >= 0.65 * miss.area and not wrong),
        false=wrong,
        matchedM2=hit * g * g,
        excessM2=(added.area - hit) * g * g,
        missingM2=(miss.area - hit) * g * g,
        neighbour=bool(pick and any(added.intersection(z).area * g * g > 1e-6 for z in others)),
    )


def judge(key, pack):
    if (
        pack["candidates"] != digest(WORK / (key + ".json"))
        or pack["source"] != digest(SOURCE / (key + ".json"))
        or pack["exclusions"] != digest(WORK / (key + "-exclusions.json"))
    ):
        raise ValueError("Changed trial")
    base = read(PREVIOUS / "stress-predictions.json")["groups"][key]["selected"]
    items = read(SOURCE / (key + ".json"))["items"]
    rows, _ = load(key)
    y = labels(key, rows)
    hits = (y[:, 0] >= 0.65) & (y[:, 1] >= 0.65)
    other = exclusions(key)
    i = 0
    for r in rows:
        k = r["key"]
        win = hits[i : i + r["count"]]
        i += len(win)
        f = pack["proposals"].get(k, {})
        raw = items[int(k)]
        p, truth = from_wkt(raw["start"]), from_wkt(raw["reference"])
        data = dict(
            key=k,
            group=key,
            uid=r["uid"],
            kind=r["kind"],
            candidate=bool(r["count"]),
            viable=bool(win.any()),
            withNeighbours=bool(other[r["uid"]]),
            deferred=f.get("mapped", {}).get("deferred"),
        )
        for name in ("before", "aerial", "mapped"):
            pick = f.get(name)
            if not pick or pick.get("deferred"):
                pick = base.get(k)
            data[name] = measure(p, truth, pick, raw["g"], other[r["uid"]])
        yield data


def summarise(rows, kind, methods=("before", "aerial", "mapped"), count_viable=True):
    subset = [r for r in rows if r["kind"] == kind]
    out = dict(
        n=len(subset),
        viable=sum(r["viable"] for r in subset) if count_viable else None,
        withCandidate=sum(r["candidate"] for r in subset),
        withNeighbours=sum(r["withNeighbours"] for r in subset),
        blocked=sum(r["deferred"] == "neighbour" for r in subset),
    )
    for key in methods:
        s = {
            t: sum(r[key][t] for r in subset)
            for t in (
                "recovered",
                "changed",
                "false",
                "excessM2",
                "matchedM2",
                "missingM2",
                "neighbour",
            )
        }
        s["misses"] = len(subset) - s["recovered"] if kind == "level" else None
        s["iou"] = np.mean([r[key]["iou"] for r in subset])
        s["worse"] = sum(r[key]["iou"] + 1e-7 < r["before"]["iou"] for r in subset)
        out[key] = s
    return out


def score(output=OUT):
    model = replay.weights()
    data = read(output / "stress-predictions.json")
    pred = read(output / "predictions.json")
    if (
        data["local"] != digest(output / "predictions.json")
        or data["previous"] != model["challenge"]
        or pred["source"] != digest(SOURCE / "local.json")
        or pred["code"] != digest(Path(replay.__file__))
        or pred["guard"] != digest(Path(replay.guard.__file__))
    ):
        raise ValueError("Changed predictions")
    replay.last.base.score(output, PREVIOUS)
    rows = [r for g in GROUPS[2:] for r in judge(g, data["groups"][g])]
    summary = {k: summarise(rows, k) for k in ("intact", "level")}
    for k, d in summary.items():
        old = read(PREVIOUS / "stress.json")["summary"][k]
        if (
            d["n"] != old["n"]
            or abs(d["before"]["iou"] - old["after"]) > 1e-10
            or d["before"]["recovered"] != old["recovered"]
        ):
            raise ValueError("Different previous trial")
        print(k, d)
    write(
        output / "stress.json",
        dict(
            summary=summary,
            rows=[
                r
                for r in rows
                if r["kind"] == "level"
                or r["deferred"]
                or any(r[t]["changed"] for t in ("before", "mapped", "aerial"))
            ],
            forecast=digest(output / "stress-predictions.json"),
            code=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    import sys

    score(OUT / "first" if "--first" in sys.argv else OUT)

"""Audit matching, secondary surfaces and the width of the unseen candidate bottleneck."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import Polygon, area, from_wkt, intersection, polygons

from . import freeze_oblique_eaves as freeze
from .collect_oblique_eaves import EVAL, previous
from .judge_return_drawings import TESTS, inputs, last, measure, summarise, targets
from .reserve_oblique_roofs import CACHE, DEST, NAME, OUT, WORK, digest, include_wave, read, write


def audit(r, source, t, after, near):
    # Oracle analysis only. Never use these labels or matches for inference.
    target = t.difference(from_wkt(r["p"]))
    rings = source["q"]
    n = len(rings)
    if n != r["count"] or r["uid"] != source["uid"]:
        raise ValueError("Candidate bank changed")
    out = dict(count=n, best=None, matched=0, first=False, surface=False, held=False, clear=False)
    if n:
        shapes = polygons(rings)
        hit = area(intersection(shapes, target))
        match = hit >= 0.65 * np.maximum(area(shapes), target.area)
        j = int(np.argmax(hit / (target.area + area(shapes) - hit)))
        out.update(
            best=j,
            matched=int(match.sum()),
            first=bool(r.get("j") is not None and r["j"] >= 0 and match[r["j"]]),
            clear=any(
                all(min(q.distance(o), from_wkt(r["p"]).distance(o)) * r["g"] > 1.25 for o in near)
                for q in shapes[match]
            ),
        )
    for key, field in [("separate", "surface"), ("draft", "held")]:
        item = after.get(key)
        if item and "part" in item:
            q = Polygon(item["part"])
            out[field] = q.intersection(target).area >= 0.65 * max(q.area, target.area)
    return out


def label(r):
    c = r["audit"]
    if r["after"]["recovered"]:
        return "drawn"
    if c["surface"]:
        return "separate match"
    if c["held"]:
        return "draft match"
    if not c["matched"]:
        return "no matching proposal"
    if not c["clear"]:
        return "close or shared wall"
    return "first choice held" if c["first"] else "skipped in ranking"


def eval_group(g, legacy, sums):
    changes = OUT / (g + "-changes.json")
    if digest(changes) != sums["changes"] or digest(CACHE / (g + ".json")) != sums["evidence"]:
        raise ValueError("Re-freeze drawings")
    updated = read(changes)
    rows, prior = previous(g)
    if g == NAME:
        raw = [s for _, items, _, _ in inputs(OUT) for s in items]
    for i, (r, old, (truth, near)) in enumerate(zip(rows, prior, targets(g), strict=True)):
        new = updated.get(str(i), old)
        uid = r["uid"]
        if uid != truth["uid"]:
            raise ValueError("Changed roof")
        p = from_wkt(r["p"])
        ref = from_wkt(truth["reference"])
        metrics = [measure(p, ref, v["pick"], r["g"], near) for v in (old, new)]
        earlier = legacy.get((g, i))
        if g != NAME and (earlier["fitted"] != metrics[0] or earlier["uid"] != uid):
            raise ValueError("Changed benchmark")
        if any(a["neighbour"] for a in metrics):
            raise ValueError(("Mapped join", uid))
        if new is not old:
            patch = Polygon((new["pick"] or new["separate"])["part"])
            if any(min(p.distance(o), patch.distance(o)) * r["g"] <= 1.25 for o in near):
                raise ValueError("Lost clearance")
        kind = truth["kind"]
        name = uid[3:11] + ("-C" if kind == "intact" else "")
        row = dict(
            id=name,
            uid=uid,
            group=g,
            index=i,
            kind=kind,
            tile=r["tile"],
            candidate=bool(r["count"]),
            withNeighbours=bool(near),
            deferred=old["action"],
            decision=new["action"],
            separate=bool(new.get("separate")),
            before=metrics[0],
            after=metrics[1],
            focus=bool(earlier and earlier["focus"]),
            changed=new is not old,
        )
        if g == NAME and kind == "level":
            row["audit"] = audit(r, raw[i], ref, new, near)
            row["reason"] = label(row)
        yield row


def main():
    sealed = read(OUT / "sealed.json")
    if (
        sealed["model"] != digest(OUT / "model.json")
        or sealed["source"] != digest(OUT / "baseline.json")
        or sealed["freezer"] != digest(Path(freeze.__file__))
        or sealed["local"] != digest(OUT / "predictions.json")
    ):
        raise ValueError("Different run")
    last.base.score(OUT, DEST)
    loc = read(OUT / "local.json")
    if len(loc["scores"]) != 190 or any(
        a["metrics"]["new"] != a["metrics"]["prior"] for a in loc["scores"]
    ):
        raise ValueError("Different local results")
    legacy = {
        (r["group"], r["index"]): r
        for g in ["standard", "trial", "confirm", "fresh", "new", "check"]
        for r in read(WORK / (g + "-scores.json"))
    }
    result = {}
    all_rows = []
    for g in EVAL:
        rows = list(eval_group(g, legacy, sealed["output"][g]))
        all_rows += rows
        write(CACHE / (g + "-scores.json"), rows)
        print(g, len(rows), flush=True)
    sets = {
        "original": TESTS,
        "known": ("trial", "confirm"),
        "archive": EVAL[:-1],
        "fresh": [NAME],
        "drafts": TESTS,
    }
    for key, groups in sets.items():
        chosen = [a for a in all_rows if a["group"] in groups and (key != "drafts" or a["focus"])]
        result[key] = {
            k: summarise(chosen, k, ("before", "after"), False)
            for k in ["level", "intact"]
            if any(r["kind"] == k for r in chosen)
        }
    recent = [a for a in all_rows if "audit" in a]
    result.update(
        changes=[r for r in all_rows if r["changed"]],
        local=loc["stats"],
        reasons=Counter(r["reason"] for r in recent),
        proposals={
            k: sum(bool(r["audit"][k]) for r in recent if not r["after"]["recovered"])
            for k in ["matched", "first", "clear", "held", "surface"]
        },
    )
    write(OUT / "results.json", result)
    write(OUT / "fresh-audit.json", recent)
    with open(OUT / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        keys = ["recovered", "false", "iou", "missingM2", "excessM2", "neighbour"]
        writer.writerow(
            ["group", "tile", "id", "kind", "action", "afterAction", "heldSeparate", "reason"]
            + [a + "_" + k for a in ("before", "after") for k in keys]
        )
        for r in all_rows:
            writer.writerow(
                [
                    r["group"],
                    r["tile"],
                    r["id"],
                    r["kind"],
                    r["deferred"],
                    r["decision"],
                    r["separate"],
                    r.get("reason", ""),
                ]
                + [r[a][k] for a in ("before", "after") for k in keys]
            )
    print(result["reasons"], result["proposals"])


if __name__ == "__main__":
    with include_wave():
        main()

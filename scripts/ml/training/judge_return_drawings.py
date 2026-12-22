"""Score frozen drawings on the full tests. Account for overhangs, misses and map conflicts."""

from shapely import Polygon, from_wkt

from .collect_return_profiles import (
    CACHE,
    DEST,
    GROUPS,
    PREVIOUS,
    ROOT,
    TESTS,
    WORK,
    digest,
    inputs,
    read,
    records,
    write,
)
from .freeze_return_drawings import fixed
from .replay_eave_continuity import last
from .review_roof_student import refs
from .score_lower_sections import measure, summarise

MODES = ("before", "strict", "expanded", "unrestricted", "fitted")


def targets(g):
    if g not in GROUPS:
        yield from refs(g)
        return
    folder = DEST / g
    checks = {t: s[2] for t, s, *_ in read(folder / "reserve.json")["tiles"]}
    for t, entries, near, _ in inputs(folder):
        f = ROOT / (t + "-labels.json")
        if digest(f) != checks[t]:
            raise ValueError("Different references")
        for entry, truth in zip(entries, read(f), strict=True):
            if entry["uid"] != truth["uid"]:
                raise ValueError("Different subjects")
            yield truth, near[entry["uid"]]


def check(g):
    wave = g if g in GROUPS else "trial"
    folder = DEST / wave
    sealed = read(folder / "sealed.json")
    z = sealed["results"][g]
    if (
        fixed() != read(DEST / "model.json")
        or sealed["weights"] != digest(DEST / "model.json")
        or sealed["allocation"] != digest(folder / "reserve.json")
        or sealed["local"] != digest(DEST / "predictions.json")
        or z["baseline"] != digest((WORK if g in GROUPS else CACHE) / (g + "-guarded.json"))
        or z["predictions"] != digest(WORK / (g + "-endpoints.json"))
        or z["evidence"] != digest(WORK / (g + "-fit.json"))
    ):
        raise ValueError("Different sealed wave")


def review(g, focus):
    check(g)
    rows, old = records(g)
    details = read(WORK / (g + "-endpoints.json"))
    for i, (r, a, (truth, other)) in enumerate(zip(rows, old, targets(g), strict=True)):
        t = details.get(str(i), {})
        uid = r["uid"]
        if truth["uid"] != uid or t.get("uid", uid) != uid:
            raise ValueError("Different image")
        p, ref = from_wkt(r["p"]), from_wkt(truth["reference"])
        measures = {}
        for name in MODES:
            pick = t.get(name, a)["pick"]
            if name in t:
                section = Polygon((pick or t[name]["separate"])["part"])
                if any(min(section.distance(o), p.distance(o)) * r["g"] <= 1.25 for o in other):
                    raise ValueError("Insufficient clearance")
            measures[name] = measure(p, ref, pick, r["g"], other)
            if measures[name]["neighbour"]:
                raise ValueError("Mapped overlap")
        label = uid[3:11] + ("-C" if truth["kind"] == "intact" else "")
        reason = (
            "no fit"
            if not t
            else "shared or close wall"
            if not t["isolated"]
            else "weak edge or contact"
            if not t["closed"]
            else "dark seam"
            if t["dark"]
            else t.get("fitted", {}).get(
                "hold", t.get("fitted", {}).get("action", "below acceptance")
            )
        )
        yield dict(
            id=label,
            group=g,
            index=i,
            kind=truth["kind"],
            uid=uid,
            candidate=bool(r["count"]),
            withNeighbours=bool(other),
            deferred=a["action"],
            focus=(g, i) in focus,
            why=reason,
            score=t.get("score"),
            **measures,
        )


def total(rows):
    return {
        k: summarise(rows, k, MODES, False)
        for k in ("level", "intact")
        if any(r["kind"] == k for r in rows)
    }


def run(wave):
    before = read(CACHE / "all.json")
    focus = {
        (r["group"], r["index"])
        for r in before
        if r["focus"] and r["deferred"] == "check" and r["draft"]["recovered"]
    }
    if len(focus) != 23:
        raise ValueError("Different outstanding drafts")
    sets = {"trial": ["trial"]} if wave == "trial" else {"confirm": ["confirm"]}
    if wave == "trial":
        sets.update(standard=TESTS, fresh=["fresh"], new=["new"], check=["check"])
    report = {}
    for name, groups in sets.items():
        rows = [r for g in groups for r in review(g, focus)]
        write(WORK / (name + "-scores.json"), rows)
        report[name] = total(rows)
        if name == "standard":
            report["drafts"] = total([r for r in rows if r["focus"]])
        if name not in GROUPS:
            old = {(r["group"], r["index"]): r for r in before if r["group"] in groups}
            for r in rows:
                previous = old[r["group"], r["index"]]
                if previous["safe"] != r["before"] or previous["uid"] != r["uid"]:
                    raise ValueError("Earlier score changed")
    if wave == "trial":
        last.base.score(DEST, PREVIOUS)
        scores = read(DEST / "local.json")["scores"]
        if len(scores) != 190 or any(r["metrics"]["prior"] != r["metrics"]["new"] for r in scores):
            raise ValueError("Local regression")
    else:
        report["combined"] = total(sum([read(WORK / (g + "-scores.json")) for g in GROUPS], []))
    write(DEST / wave / "scores.json", report)
    for name, result in report.items():
        for k, t in result.items():
            print(
                name,
                k,
                t["n"],
                [(t[m]["misses"], t[m]["false"], round(100 * t[m]["iou"], 4)) for m in MODES],
            )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])

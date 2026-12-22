"""Only open evaluation targets after freezing predictions. Count abstentions in full."""

from collections import Counter
from pathlib import Path

from shapely import from_wkt

from .blind_student_inputs import ROOT, inputs
from .replay_roof_student import verify
from .score_contact_decision import TESTS, last, references
from .score_lower_sections import measure, summarise
from .student_roof_data import DEST, WORK, digest, prev, read, write

TAGS = {"standard": TESTS, "fresh": ("fresh",), "new": ("new",)}
METHODS = ("base", "control", "photo", "before", "after", "review")


def targets(g):
    if g != "new":
        yield from references(g)
        return
    checks = {t: checks[2] for t, checks, *_ in read(DEST / "reserve.json")["tiles"]}
    for t, entries, near, _ in inputs():
        f = ROOT / (t + "-labels.json")
        if digest(f) != checks[t]:
            raise ValueError("Different label set")
        for x, r in zip(entries, read(f), strict=True):
            if r["uid"] != x["uid"]:
                raise ValueError("Wrong order")
            yield r, near[r["uid"]]


def choices(a):
    m = a["measured"]
    return dict(
        base=a["base"],
        control=a["control"]["pick"],
        photo=a["photo"]["pick"],
        before=a["old"]["pick"],
        after=m["pick"],
        review=m["pick"] or m["draft"],
    )


def assess(g, focus):
    records = read(WORK / (g + "-photo.json"))["rows"]
    output = read(WORK / (g + "-sealed.json"))
    for i, (r, a, (t, near)) in enumerate(zip(records, output, targets(g), strict=True)):
        if r["uid"] != a["uid"] or t["uid"] != r["uid"] or r["key"] != a["key"]:
            raise ValueError("Changed subject")
        p = from_wkt(r["p"])
        truth = from_wkt(t["reference"])
        seen = {}
        scores = {}
        for k, q in choices(a).items():
            z = str(q["outline"]) if q else ""
            if z not in seen:
                seen[z] = measure(p, truth, q, r["g"], near)
            if seen[z]["neighbour"]:
                raise ValueError("Crosses mapped neighbour")
            scores[k] = seen[z]
        is_target = (g, r["key"]) in focus
        if is_target and (scores["before"]["recovered"] or t["kind"] != "level"):
            raise ValueError("Changed focus")
        m = a["measured"]
        yield dict(
            uid=r["uid"],
            group=g,
            key=r["key"],
            index=i,
            kind=t["kind"],
            candidate=bool(r["count"]),
            withNeighbours=bool(near),
            focus=is_target,
            clearance=r["clearance"],
            source=m.get("source"),
            deferred=m["action"],
            score=m.get("score"),
            photoAction=a["photo"]["action"],
            photoScore=a["photo"].get("score"),
            **scores,
        )


def local():
    last.base.score(DEST, prev.DEST)
    data = read(DEST / "local.json")
    old = read(prev.DEST / "local.json")
    if (
        read(DEST / "predictions.json")["changes"]
        != read(prev.DEST / "predictions.json")["changes"]
    ):
        raise ValueError("Local mutation")
    check = {
        r["code"]: r["metrics"]["new"]["iou"] for r in data["scores"] if r["code"] in ("227", "238")
    }
    if len(check) != 2 or len(data["scores"]) != 190:
        raise ValueError("Missing local controls")
    for r, s in zip(data["scores"], old["scores"], strict=True):
        if (
            r["id"] != s["id"]
            or abs(r["metrics"]["new"]["iou"] - s["metrics"]["new"]["iou"]) > 1e-8
        ):
            raise ValueError("Local change")
    preds = read(WORK / "local-sealed.json")
    print("Protected", check)
    return dict(
        stats=data["stats"],
        protected=check,
        actions=Counter(r["photo"]["action"] for r in preds),
        qualified=sum(r["photo"].get("qualified", False) for r in preds),
    )


def run():
    verify()
    original = read(prev.DEST / "standard-recheck.json")["changed"]
    focus = {(r["group"], r["key"]) for r in original if r["focus"] and not r["after"]["recovered"]}
    if len(focus) != 46:
        raise ValueError("Wrong subset")
    prior = read(prev.DEST / "comparison.json")["summary"]
    result = {}
    for tag, groups in TAGS.items():
        rows = [a for g in groups for a in assess(g, focus)]
        report = {k: summarise(rows, k, METHODS, False) for k in ("level", "intact")}
        if tag == "standard":
            sub = [r for r in rows if r["focus"]]
            if len(sub) != 46:
                raise ValueError("Missing cases")
            report["focus"] = summarise(sub, "level", METHODS, False)
            print("focus", Counter(r["deferred"] for r in sub))
        for k, rec in report.items():
            if tag in prior and k != "focus":
                for method, original in (("before", "safe"), ("base", "photo")):
                    for key in ("misses", "false", "recovered", "iou"):
                        if (
                            abs((rec[method][key] or 0) - (prior[tag][k][original][key] or 0))
                            > 1e-8
                        ):
                            raise ValueError((tag, k, method, key, "Different baseline"))
            print(
                tag,
                k,
                rec["n"],
                [
                    (rec[m]["misses"], rec[m]["false"], round(rec[m]["iou"] * 100, 4))
                    for m in METHODS
                ],
            )
        result[tag] = report
        write(WORK / (tag + "-score.json"), rows)
    write(
        DEST / "comparison.json",
        dict(
            summary=result,
            local=local(),
            freeze=digest(DEST / "freeze.json"),
            scorer=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()

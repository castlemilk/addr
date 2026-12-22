"""Score sealed outcomes including empty inputs, no-op controls and the exact 53 misses."""

from collections import Counter
from pathlib import Path

from shapely import Polygon, from_wkt

from . import replay_contact_decision as replay
from .lower_section_neighbours import exclusions
from .replay_eave_continuity import last
from .score_lower_sections import measure, summarise
from .section_contact_data import (
    DEST,
    OUT,
    WORK,
    bank,
    digest,
    inputs,
    labels,
    manifest,
    read,
    write,
)
from .section_rank_data import TESTS, tables

METHODS = ("before", "photo", "after")
SETS = {"standard": TESTS, "wide": ("wide",), "fresh": ("fresh",)}


def verify():
    lock = read(DEST / "freeze.json")
    if (
        lock["local"] != digest(DEST / "predictions.json")
        or lock["model"] != digest(DEST / "model.json")
        or lock["fresh"] != digest(WORK / "fresh.json")
        or lock["code"] != digest(Path(replay.__file__))
    ):
        raise ValueError("Changed model")
    replay.weights()
    for g in replay.EVAL:
        data = lock["groups"][g]
        if data["data"] != digest(WORK / (g + "-contact.json")) or data["pred"] != digest(
            WORK / (g + "-drawings.json")
        ):
            raise ValueError("Changed prediction")


def references(g):
    if g in TESTS:
        neighbour = exclusions(g)
        items = read(bank.SOURCE / (g + ".json"))["items"]
        for r in read(WORK / (g + "-contact.json"))["rows"]:
            item = items[int(r["key"])]
            yield item, neighbour[item["uid"]]
    if g == "wide":
        for _, rows, _, _, other in tables(g, context=True, judge=True):
            for r in rows:
                yield r, other[r["uid"]]
    if g == "fresh":
        for t, checks, *_ in manifest(g):
            data, other, _ = inputs(t, checks)
            for row, label in zip(data, labels(t, checks), strict=True):
                if row["uid"] != label["uid"]:
                    raise ValueError("Bad pair")
                yield label, other[row["uid"]]


def compare(g, focus):
    base = read(WORK / (g + "-contact.json"))["rows"]
    results = read(WORK / (g + "-drawings.json"))
    for i, (r, a, (t, other)) in enumerate(zip(base, results, references(g), strict=True)):
        if a["uid"] != r["uid"] or t["uid"] != r["uid"] or a["key"] != r["key"]:
            raise ValueError("Different subject")
        key = g, r["key"]
        p = from_wkt(r["p"])
        ref = from_wkt(t["reference"])
        match = False
        if r["ring"] and t["kind"] == "level":
            part = Polygon(r["ring"])
            missing = ref.difference(p)
            hit = part.intersection(missing).area
            match = hit >= 0.65 * max(missing.area, part.area)
        measures = {
            name: measure(
                p, ref, r["prior"] if name == "before" else a[name]["pick"], r["g"], other
            )
            for name in METHODS
        }
        if key in focus and (not match or measures["before"]["changed"]):
            raise ValueError("First choice changed")
        yield dict(
            uid=r["uid"],
            group=g,
            key=r["key"],
            index=i,
            kind=t["kind"],
            candidate=bool(r["count"]),
            first=match,
            focus=key in focus,
            withNeighbours=bool(other),
            deferred=a["after"]["action"],
            photoAction=a["photo"]["action"],
            **measures,
        )


def evaluate():
    verify()
    old = read(OUT / "stress.json")["rows"]
    focus = {
        (r["group"], r["key"])
        for r in old
        if r["viable"]
        and not r["before"]["recovered"]
        and r["top"]["first"]
        and r["deferred"] == "no change"
    }
    if len(focus) != 53:
        raise ValueError("Wrong subset")
    last.base.score(DEST, OUT)
    loc = read(DEST / "local.json")
    if read(DEST / "predictions.json")["changes"] != read(OUT / "predictions.json")["changes"]:
        raise ValueError("Local change")
    protected = {
        r["code"]: r["metrics"]["new"]["iou"] for r in loc["scores"] if r["code"] in ("227", "238")
    }
    assert len(protected) == 2
    totals = {}
    for tag, groups in SETS.items():
        rows = [r for g in groups for r in compare(g, focus)]
        summary = {k: summarise(rows, k, METHODS, False) for k in ("level", "intact")}
        for k, info in summary.items():
            if tag != "fresh":
                old = read(OUT / ("stress.json" if tag == "standard" else "wide.json"))["summary"][
                    k
                ]["after"]
                for m in ("iou", "recovered", "false", "neighbour"):
                    if abs(old[m] - info["before"][m]) > 1e-8:
                        raise ValueError("Different baseline")
            print(
                tag,
                k,
                info["n"],
                [
                    (
                        info[m]["misses"],
                        info[m]["false"],
                        round(info[m]["iou"] * 100, 4),
                        info[m]["neighbour"],
                    )
                    for m in METHODS
                ],
            )
        if tag == "standard":
            subset = [r for r in rows if r["focus"]]
            summary["subset"] = {
                m: dict(
                    recovered=sum(r[m]["recovered"] for r in subset),
                    actions=Counter(
                        r["deferred" if m == "after" else "photoAction"] for r in subset
                    ),
                )
                for m in METHODS[1:]
            }
            print("53 first", summary["subset"])
        if any(r[m]["neighbour"] for r in rows for m in METHODS):
            raise ValueError("Neighbour joined")
        write(DEST / (tag + ".json"), dict(summary=summary, rows=rows))
        totals[tag] = summary
    write(
        DEST / "results.json",
        dict(
            frozen=digest(DEST / "freeze.json"), protected=protected, local=loc["stats"], **totals
        ),
    )


if __name__ == "__main__":
    evaluate()

"""Local, offline review of the whole observation and the actual saved frame."""

import json
import os
from pathlib import Path

from PIL import Image

from . import check_whole_eaves as check
from . import judge_whole_eaves as judge
from .collect_eave_shadow_join import digest, read
from .reserve_whole_eaves import OUT, WORK


def photo(r):
    path = Path(r["photo"]["path"]).resolve()
    if digest(path) != r["photo"]["sha256"]:
        raise ValueError(path)
    with Image.open(path) as im:
        w, h = im.size
    return dict(width=w, height=h, src=os.path.relpath(path, OUT.resolve()))


def local():
    source = read(WORK / "frozen.json")["local"]
    scores = read(judge.DETAIL)
    blind = {r["code"]: r for r in scores["photo"]}
    lookup = {r["code"]: (r, k) for k in ["edited", "accepted"] for r in scores[k]}
    notes = {r["code"]: r for r in read(OUT / "review-v2.json")["rows"]}
    context = {r["code"]: r for r in read(WORK / "context.json")["local"]}
    safe = {r["code"]: r for r in read(WORK / "stress.json")["local"]}
    actual = {r["code"]: r for r in read(check.DETAIL)["photo"]}
    for x in source:
        k = x["code"]
        n, cohort = lookup[k]
        ident = n["number"]
        row = context[k]
        raw = x["shapes"]
        decision = safe[k]
        paths = dict(
            old=raw["before"],
            rays=decision["shapes"]["protected"],
            wide=row["shapes"]["context"],
            first=raw["trial"],
            ref=n["truth"],
        )
        item = dict(
            id=str(ident or k),
            group=cohort,
            frame=row["frame"],
            paths=paths,
            contact=row["contact"],
            meta=decision["reason"],
            base=n["values"]["before"]["iou"],
            **photo(x),
        )
        if k in notes:
            paths["manual"] = [notes[k]["trace"], []]
            item.update(note=notes[k]["evidence"], confidence=notes[k]["confidence"])
        if k in blind:
            paths["blind"] = blind[k]["truth"]
            item["independent"] = blind[k]["evidence"]["evidence"]
            value = actual[k]["values"]
            item["read"] = [value["before"]["iou"], value["rays"]["iou"]]
        yield item


CHALLENGE = {
    "85C3E221": "Tree and grass texture dominate the marked area. The building is hard to verify in this image. Check the capture date before treating it as a label.",
    "C1DF29AF": "The proposed end extends off the tiles onto the grass beside the path. The contrast with the path is misleading.",
    "7AC1EE25": "The lighter surface appears to continue to the projected edge, past the survey. Check the roof level and capture date. The survey disagreement remains counted.",
    "3D10818F": "The left corner runs through dark shade beside the hedge. Check for a real recess before joining those sides.",
    "35378AA0": "The extrapolated corner crosses the garden. The supporting sides belong to offset wings and should terminate at separate returns.",
    "0720DFB9": "The right projection crosses a dark gap and a pale surface. Check the open area at the inner corner.",
}


def stress():
    input_rows = read(check.run.DATA)["survey"][::2]
    protected = read(WORK / "stress.json")["clean"]
    for x, c, m in zip(input_rows, protected, read(check.DETAIL)["crop"], strict=True):
        if c["code"] != x["code"] or c["code"] != m["code"]:
            raise ValueError("Bad pair")
        a = m["values"]["rays"]
        group = (
            "error" if a["falseCut"] or a["falseAdd"] else "pass" if a["maxM"] <= 0.35 else "miss"
        )
        if group != "error" and not (a["changed"] and (a["maxM"] < 0.2 or a["missing"] > 5)):
            continue
        paths = dict(
            old=x["shapes"]["before"],
            wide=x["shapes"]["contour"],
            rays=c["shapes"]["protected"],
            ref=m["truth"],
        )
        if group == "error":
            note = (
                CHALLENGE[x["code"][3:11]]
                if a["falseAdd"]
                else "Straightening cut a small piece of the original. The safeguard restores the original vertices here."
            )
        else:
            note = "Only the input polygon was clipped. The photo is unchanged. The known corners are exact in this test."
        yield dict(
            id=x["code"][3:11],
            paths=paths,
            frame=x["frame"],
            group=group,
            note=note,
            contact=x["contact"],
            base=m["values"]["before"]["iou"],
            meta=c["reason"],
            **photo(x),
        )


def build():
    records = list(local())
    examples = list(stress())
    rank = [
        220,
        223,
        212,
        213,
        221,
        312,
        207,
        211,
        218,
        219,
        222,
        227,
        238,
        76,
        126,
        190,
        310,
        231,
        232,
    ]
    order = list(map(str, rank))
    records.sort(key=lambda r: order.index(r["id"]) if r["id"] in order else 999)
    records = (
        records[: len(rank)]
        + [r for r in examples if r["group"] == "error"]
        + [r for g in ("pass", "miss") for r in [v for v in examples if v["group"] == g][:6]]
        + records[len(rank) :]
    )
    if len(set(r["id"] for r in records)) != len(records):
        raise ValueError("Ambiguous record")
    template = Path(__file__).with_name("show_whole_eaves.html").read_text()
    (OUT / "index.html").write_text(
        template.replace(
            "@@RECORDS@@", json.dumps(records, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    print(len(records))


if __name__ == "__main__":
    build()

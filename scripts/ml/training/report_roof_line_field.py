"""Render aligned before, after and reference drawings using the frozen predictions."""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .. import evaluate_valleys as signed
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .report_shadow_valleys import board
from .roof_line_field_data import OUT, WORK
from .score_stepped_roofs import shell
from .small_eave_returns import read

COLORS = dict(ridge="#8cf3a3", hip="#79d8ff", valley="#f2a1fb")


def example(im, bounds, before, after, refs, title, file):
    def strokes(lines):
        return [(np.asarray(q["points"]), COLORS[q["kind"]]) for q in lines if q["kind"] in COLORS]

    xmin, ymin, xmax, ymax = np.asarray(bounds)
    margin = max(3, 0.08 * max(xmax - xmin, ymax - ymin))
    box = tuple(np.rint([xmin - margin, ymin - margin, xmax + margin, ymax + margin]).astype(int))
    board(
        OUT / file,
        [
            ("Source aerial", im, box, [], "Original capture"),
            ("Previous drawing", im, box, strokes(before), "Ridge · green     Hip · blue"),
            ("Wider candidates", im, box, strokes(after), "Valley · magenta"),
            ("Reference", im, box, strokes(refs), "Independent marked lines"),
        ],
        title,
    )


def render():
    local = read(OUT / "mooroolbark-results.json")
    prior = read(bench.LOCAL)
    after = read(WORK / "mooroolbark-after.json")

    def gain(rec):
        return rec["after"]["valley"]["coveredM"] - rec["before"]["valley"]["coveredM"]

    best = max(local["cases"], key=lambda r: (gain(r), r["added"]))
    by_uid = {row[2]["id"]: row for row in signed.human_cases(Path("data"))}
    for rec in local["cases"]:
        if rec["id"] not in (best["id"], "4fa078ff5ac6a8d4"):
            continue
        uid = rec["id"]
        r, scene, _, _, checked, img = by_uid[uid]
        rev = read(Path("data/scenes") / scene["id"] / "review.json")
        edit = next(o for o in rev["objects"] if o["id"] == r["reviewObject"])["roof_line_edits"]
        inv = np.linalg.inv(np.c_[np.asarray(scene["pixel_to_meters"]), [0, 0, 1]])
        refs = [
            dict(kind=k, points=(np.c_[xy, [1, 1]] @ inv)[:, :2].tolist())
            for k, xy in signed.reviewed_segments(edit)
        ]
        roof = shell(prior[uid]["outline"] or prior[uid]["eave"])
        title = scene["title"].split(",")[0].title()
        if uid == "a1622e674e939083":
            title = "21A Sweetland Road"
        if uid == "19e7744ed31b7627":
            title = "Mooroolbark, adjoining roof"
        example(
            img,
            roof.bounds,
            prior[uid]["lines"],
            after[uid]["lines"],
            refs,
            title
            + "  ·  "
            + (
                "Fully checked"
                if checked
                else "Partial human edit. Reference shows independently changed lines."
            ),
            "local-" + uid + ".jpg",
        )
    cases = read(WORK / "survey-cases.json")

    def extras(r):
        return r["after"]["valley"]["false"] - r["before"]["valley"]["false"]

    choices = [
        (
            "survey-recovery.jpg",
            max(
                cases,
                key=lambda r: (
                    r["after"]["valley"]["matched"] - r["before"]["valley"]["matched"],
                    gain(r),
                ),
            ),
        ),
        ("survey-false-lines.jpg", max(cases, key=lambda r: (extras(r), -gain(r)))),
    ]
    for file, r in choices:
        group, uid = r["group"], r["id"]
        folder = aerial.WORK / group
        row = next(x for x in read(folder / "inputs.json") if x["id"] == uid)
        ref = bench.truth(row, read(folder / "answers.json")[uid])
        refs = [
            dict(kind=k, points=(np.array(q) / row["g"]).tolist())
            for k, vals in ref.items()
            for q in vals
        ]
        base = read(WORK / "before" / group / (uid + ".json"))["lines"]
        new = read(WORK / (group + "-after.json"))[uid]["lines"]
        with Image.open(folder / (uid + ".png")) as im:
            example(
                im,
                shell(read(folder / "graphs" / (uid + ".json"))).bounds,
                base,
                new,
                refs,
                group.split("-")[1].title()
                + "  ·  Survey and aerial imagery © swisstopo  ·  "
                + uid[3:11],
                file,
            )
    return best, choices


def confirmation_example():
    rows = read(WORK / "confirmation-cases.json")

    def change(r):
        a, b = r["before"]["valley"], r["confirmed"]["valley"]
        return (b["matched"] - a["matched"], b["coveredM"] - a["coveredM"])

    r = max(
        (q for q in rows if q["before"]["valley"]["false"] == q["confirmed"]["valley"]["false"]),
        key=change,
    )
    group, uid = r["group"], r["id"]
    folder = aerial.WORK / group
    row = next(t for t in read(folder / "inputs.json") if t["id"] == uid)
    truth = bench.truth(row, read(folder / "answers.json")[uid])
    old = read(WORK / "before" / group / (uid + ".json"))["lines"]
    trial = read(WORK / (group + "-observations.json"))[uid]

    def valleys(lines):
        return [(q["points"], COLORS["valley"]) for q in lines if q["kind"] == "valley"]

    with Image.open(folder / (uid + ".png")) as im:
        pad = 4
        bounds = tuple(
            np.rint(
                np.asarray(shell(read(folder / "graphs" / (uid + ".json"))).bounds)
                + [-pad, -pad, pad, pad]
            ).astype(int)
        )
        views = [
            ("Previous automatic", valleys(old), "Previous valley drawing"),
            ("Extra checks", valleys(old + trial["confirmed"]), "Accepted additional valleys"),
            ("Wider candidates", valleys(old + trial["options"]), "Includes strokes for review"),
            (
                "Survey",
                [(np.asarray(q) / row["g"], COLORS["valley"]) for q in truth["valley"]],
                "Independent height survey",
            ),
        ]
        board(
            OUT / "confirmation-example.jpg",
            [(t, im, bounds, lines, note) for t, lines, note in views],
            group.split("-")[1].title()
            + "  ·  Valleys only  ·  Aerial imagery and survey © swisstopo  ·  "
            + uid[3:11],
        )
    return r


if __name__ == "__main__":
    render()
    confirmation_example()
    if sys.platform == "darwin":
        os._exit(0)

"""Show the same native pixels beside each drawing and its independent reference."""

import argparse
import hashlib
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import MultiPoint

from ..scene_training import atomic_json
from . import evaluate_full_valley_lines as test
from .prepare_parallel_folds import saved
from .report_roof_faces import NAMES
from .report_roof_structure import font
from .report_valley_endpoint_drawing import panel, url

OUT = test.OUT
BASE, TRIAL = test.BEFORE, test.AFTER


def sheet(rows, path, surveyed):
    if not rows:
        return
    cols = [
        ("Original photograph", None),
        ("v33.2", "#ffac61"),
        ("v35", "#42edc7"),
    ]
    if surveyed:
        cols.append(("Reference drawing", "#dda8ff"))
    w, h, head = 242, 176, 29
    pic = Image.new("RGB", (w * len(cols) + 10, head + len(rows) * (h + 32)), "#f7f6ef")
    pen = ImageDraw.Draw(pic)
    for j, (name, _) in enumerate(cols):
        pen.text((7 + j * w, 6), name, font=font(14, True), fill="#183d36")
    for i, (label, im, roi, before, after, refs) in enumerate(rows):
        y = head + i * (h + 32)
        pen.text((7, y + 3), label, font=font(15, True), fill="#183d36")
        for j, ((_, colour), lines) in enumerate(
            zip(cols, [[], before, after, refs], strict=False)
        ):
            pic.paste(panel(im, roi, lines, colour, w - 4, h), (6 + j * w, y + 27))
    pic.save(path, quality=94)


def changes(row, v):
    field = "previous" if v == BASE else "points"
    return [q[field] for q in row["changes"] if q.get(field)]


def routes(row, v):
    return [q["points"] for q in row[v]["lines"] if q["kind"] == "valley"]


def before_after():
    scores = saved(OUT / "scores.json.gz")
    drawing = test.drawings()
    fresh = [r for r in scores if r["panel"].startswith("fresh") and r["changes"]]
    selected = []

    def delta(row, key):
        a, b = [row[v][key] for v in (BASE, TRIAL)]
        return len(b) - len(a) if isinstance(a, list) else b - a

    for name, key, sign in [
        ("Valley drawn in full", "whole", 1),
        ("Newly matched valley", "matches", 1),
        ("More of the marked valley", "coveredM", 1),
        ("Less length outside the survey marks", "unsupportedM", -1),
        ("Extra length outside the survey marks", "unsupportedM", 1),
    ]:
        options = [
            r for r in fresh if sign * delta(r, key) > 0.03 and r not in [z[1] for z in selected]
        ]
        if options:
            selected.append((name, max(options, key=lambda r: sign * delta(r, key))))
    if not selected:
        missed = [r for r in scores if r["panel"].startswith("fresh") and r[TRIAL]["missed"]]
        if missed:
            selected.append(("Valley still missed", max(missed, key=lambda r: r[TRIAL]["missed"])))
    rows, cases = [], []
    for title, r in selected:
        folder, manifest, _ = test.files(r["panel"])
        tile = r["tile"]
        labels = test.run.old.prior.data.labels
        uid, im, _, g, shift, tri = next(
            z
            for z in labels.crests.registered_roofs(
                folder, tile, test.earlier.read(manifest)["tiles"][tile]
            )
            if z[0] == r["id"]
        )
        ref = labels.swiss_lines(tri, g, shift)["valley"]
        dr = drawing[r["panel"], uid]
        before, after = changes(dr, BASE), changes(dr, TRIAL)
        if before or after:
            crop = MultiPoint(np.concatenate(before + after)).envelope.buffer(3 / g)
        else:
            before, after = routes(dr, BASE), routes(dr, TRIAL)
            crop = MultiPoint(np.asarray(ref).reshape(-1, 2)).envelope.buffer(3 / g)
        covered = [r[v]["coveredM"] for v in (BASE, TRIAL)]
        header = f"{title}    ·    {tile}    ·    {covered[0]:.1f} to {covered[1]:.1f} m of marked line on the roof"
        rows.append((header, im, crop, before, after, ref))
        cases.append(dict(example=title, panel=r["panel"], roof=uid, tile=tile, input=dr["input"]))
    sheet(rows, OUT / "fresh-lines.jpg", True)
    if rows:
        sheet([rows[0], rows[-1]] if len(rows) > 1 else rows, OUT / "two-roof-comparison.jpg", True)
    atomic_json(OUT / "pictured-roofs.json", cases)
    locals_ = []
    index = {r["id"]: r for r in scores if r["panel"] == "human"}
    for uid, im, roof, _, ref in test.run.human.references(("human", "Mooroolbark", "")):
        r = index[uid]
        dr = drawing["human", uid]
        n = [len(r[v]["matches"]) for v in (BASE, TRIAL)]
        title = f"{NAMES.get(uid, uid)}    ·    {n[0]} to {n[1]} of {r[TRIAL]['marked']} human-marked valleys"
        locals_.append((title, im, roof, routes(dr, BASE), routes(dr, TRIAL), ref["valley"]))
        if dr["changes"]:
            a, b = changes(dr, BASE), changes(dr, TRIAL)
            roi = MultiPoint(np.concatenate(a + b)).envelope.buffer(3 / dr["g"])
            sheet([(title, im, roi, a, b, ref["valley"])], OUT / f"human-detail-{uid}.jpg", True)
    sheet(locals_, OUT / "human-edits.jpg", True)


def map_sample():
    rows = saved(OUT / "mapped-drawings.json.gz")
    by = defaultdict(list)
    for r in rows:
        if r["status"] == "drawn":
            family = r["changes"][0]["family"] if r["changes"] else "unchanged"
            if family != "unchanged" or r[BASE]["valleys"]:
                by[family].append(r)
    for group in by.values():
        group.sort(key=lambda r: hashlib.sha256(("v35-native-sample/" + r["id"]).encode()).digest())
    selected, tiles, records = [], set(), []
    while len(selected) < 8:
        pending = len(selected)
        for family, group in sorted(by.items(), key=lambda kv: kv[0] == "unchanged"):
            while group:
                r = group.pop(0)
                if r["tile"] in tiles:
                    continue
                tiles.add(r["tile"])
                selected.append((family, r))
                break
            if len(selected) >= 8:
                break
        if len(selected) == pending:
            break
    images = []
    for family, r in selected:
        uid, im, roof, g, _ = next(
            test.run.batch.inputs(("mapped", r["tile"], [(r["id"], r["address"], r["pfi"])]))
        )
        base, key = test.run.batch.previous(uid, im, roof, g)
        if key != r["input"]:
            raise ValueError("Photograph and frozen drawing have different registrations")
        a, b = changes(r, BASE), changes(r, TRIAL)
        if a or b:
            roi = MultiPoint(np.concatenate(a + b)).envelope.buffer(4 / g)
        else:
            a = b = [q["points"] for q in base["lines"] if q["kind"] == "valley"]
            roi = roof
        images.append((r["address"] + "    ·    " + family, im, roi, a, b, []))
        records.append(
            dict(
                roof=uid,
                address=r["address"],
                scene=r["tile"],
                pfi=r["pfi"],
                family=family,
                input=key,
                source=r["source"],
                previous=a,
                trial=b,
                viewer=url(r["tile"], uid, "valleyspan"),
            )
        )
    for i in range(0, len(images), 4):
        sheet(images[i : i + 4], OUT / f"mooroolbark-sample-{1 + i // 4}.jpg", False)
    atomic_json(OUT / "mapped-review-sample.json", records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("survey", "mapped"))
    args = cli.parse_args()
    (before_after if args.stage == "survey" else map_sample)()

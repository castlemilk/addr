"""Publish paired accuracy, source-aligned images and the suburb-wide machine comparison."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import run_valley_endpoint_drawing as run
from .prepare_parallel_folds import saved
from .report_roof_faces import NAMES
from .report_roof_structure import font

OUT = run.OUT
BEFORE, AFTER = run.V


def url(scene, uid, model="valleyends"):
    status = "all"
    review = Path("data/scenes") / scene / "review.json"
    if review.is_file():
        objects = json.loads(review.read_text()).get("objects", [])
        if any(o["id"] == uid and o.get("status") == "superseded" for o in objects):
            status = "superseded"
    return "http://127.0.0.1:3008/scenes?" + urlencode(
        dict(
            scene=scene,
            object=uid,
            layer="model",
            valleys=model,
            frame="all",
            lots="all",
            status=status,
        )
    )


def valley_rows(graph):
    return [q for q in graph["lines"] if q["kind"] == "valley"]


def diff(row):
    old = {p["id"]: p for p in valley_rows(row[BEFORE])}
    new = {p["id"]: p for p in valley_rows(row[AFTER])}
    return [r for k, r in new.items() if k not in old], [r for k, r in old.items() if k not in new]


def panel(photo, roof, overlay, colour, width=240, height=175, faces=()):
    x0, y0, x1, y1 = roof.bounds
    step = max((x1 - x0 + 12) / width, (y1 - y0 + 12) / height)
    origin = np.array([(x1 + x0 - width * step) / 2, (y1 + y0 - height * step) / 2])
    view = photo.transform(
        (width, height),
        Image.Transform.AFFINE,
        (step, 0, origin[0], 0, step, origin[1]),
        resample=Image.Resampling.BICUBIC,
    ).convert("RGB")
    pen = ImageDraw.Draw(view)

    def pts(xy):
        return [tuple(q) for q in (np.array(xy) - origin) / step]

    for f in faces:
        for ring in (f["ring"], *f["holes"]):
            if ring:
                pen.line(pts([*ring, ring[0]]), fill="#99b4b3", width=1)
    for xy in overlay:
        coords = pts(xy)
        pen.line(coords, fill="#233e3e", width=4)
        pen.line(coords, fill=colour, width=2)
        for x, y in coords:
            pen.ellipse((x - 2, y - 2, x + 2, y + 2), fill=colour)
    return view


def render(rows, target, truth=True, versions=("v33.2 valleys", "v34.1 valleys")):
    cols = 4 if truth else 3
    w, h = 245, 158
    sheet = Image.new("RGB", (w * cols + 12, len(rows) * (h + 51) + 26), "#f6f5ee")
    pen = ImageDraw.Draw(sheet)
    for i, (name, im, roof, row, refs) in enumerate(rows):
        y = i * (h + 51)
        pen.text((8, y + 4), name, fill="#153b35", font=font(16, True))
        blocks = [
            ("Original aerial", [], [], None),
            (
                versions[0],
                [q["points"] for q in valley_rows(row[BEFORE])],
                row[BEFORE]["roofFaces"],
                "#f5ab61",
            ),
            (
                versions[1],
                [q["points"] for q in valley_rows(row[AFTER])],
                row[AFTER]["roofFaces"],
                "#65ecc1",
            ),
        ]
        if truth:
            blocks.append(("Reference valleys", refs, [], "#e6adff"))
        for j, (label, lines, faces, c) in enumerate(blocks):
            pen.text((7 + j * w, y + 25), label, fill="#35534b", font=font(13))
            sheet.paste(panel(im, roof, lines, c, w - 4, h, faces), (6 + j * w, y + 45))
    pen.text(
        (8, len(rows) * (h + 51) + 4),
        "Thin grey lines show automatic face boundaries.",
        fill="#35534b",
        font=font(12),
    )
    sheet.save(OUT / target, quality=92)


def training():
    rows = saved(OUT / "two-ended-training-results.json.gz")
    pack = run.train.pairs()
    by = {(r["id"], r["pair"]): r for r in rows}
    out = []
    for uid, item in pack.items():
        for i, p in enumerate(item["pairs"]):
            if p["matchingProposals"]:
                continue
            r = by[uid, i]
            out.append(
                dict(
                    roof=uid,
                    tile=item["tile"],
                    pair=i,
                    outcome="correctly chosen"
                    if r["selectedMatch"]
                    else "matching route ranked lower"
                    if r["searchMatch"]
                    else "no matching route",
                    original_far_end_m=r["priorFarErrorM"],
                    new_far_end_m=r["farEndpointErrorM"],
                    image_sha256=item["inputHash"],
                )
            )
    with (OUT / "103-training-valleys.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: (r["outcome"], r["roof"], r["pair"])))
    selected = []
    for title in ("correctly chosen", "matching route ranked lower", "no matching route"):
        candidates = sorted(
            (r for r in out if r["outcome"] == title), key=lambda r: r["new_far_end_m"]
        )
        representative = candidates[len(candidates) // 2]
        uid, ix = representative["roof"], representative["pair"]
        tile = pack[uid]["tile"]
        source, spec = run.old.prior.data.labels.crests.bern_sets()[tile]
        _, im, roof, g, _, _ = next(
            z
            for z in run.old.prior.data.labels.crests.registered_roofs(source, tile, spec)
            if z[0] == uid
        )
        case = pack[uid]["pairs"][ix]
        geometry = (case["competingProposal"], (np.asarray(by[uid, ix]["drawnM"]) / g).tolist())
        graphs = {
            v: dict(lines=[dict(kind="valley", points=p)], roofFaces=[])
            for v, p in zip(run.V, geometry, strict=True)
        }
        selected.append(
            (
                f"{title.capitalize()}   ·   far endpoint error {representative['original_far_end_m']:.1f} to {representative['new_far_end_m']:.1f} m",
                im,
                roof,
                graphs,
                [case["surveyedValley"]],
            )
        )
    render(selected, "training-pairs.jpg", versions=("Original competing line", "Two-ended model"))


def comparisons():
    block = saved(OUT / "per-roof.json.gz")
    drawings = run.draws()
    fresh = [r for r in block if r["panel"] != "human"]

    def score(r, k):
        return r[AFTER]["valley"][k] - r[BEFORE]["valley"][k]

    want = []
    for label, filter_, key in [
        ("Recovered valley", lambda r: score(r, "matched") > 0, lambda r: score(r, "coveredM")),
        (
            "Newly matched face",
            lambda r: r[AFTER]["faces"]["matched"] > r[BEFORE]["faces"]["matched"],
            lambda r: score(r, "coveredM"),
        ),
        ("Extra valley", lambda r: score(r, "contradicted") > 0, lambda r: len(r["added"])),
        (
            "Miss that still has a proposal",
            lambda r: r["missedWithProposedRoute"] > 0,
            lambda r: r["missedWithProposedRoute"],
        ),
    ]:
        choices = [r for r in fresh if filter_(r) and r["id"] not in [z[1]["id"] for z in want]]
        if choices:
            want.append((label, max(choices, key=key)))
    examples = {}
    for label, r in want:
        work, manifest, _ = run.source.files(r["panel"])
        tile = r["tile"]
        spec = run.old.old.read(manifest)["tiles"][tile]
        uid, im, roof, g, shift, tri = next(
            z
            for z in run.old.prior.data.labels.crests.registered_roofs(work, tile, spec)
            if z[0] == r["id"]
        )
        refs = run.old.prior.data.labels.swiss_lines(tri, g, shift)["valley"]
        dr = drawings[r["panel"], uid]
        vtitle = f"{label}   ·   {r['panel'].capitalize()} survey   ·   {tile}"
        examples[uid] = (vtitle, im, roof, dr, refs)
    if examples:
        render(list(examples.values()), "fresh-roofs.jpg")
    local = []
    lookup = {r["id"]: r for r in block if r["panel"] == "human"}
    for uid, im, roof, _, truth in run.human.references(("human", "Mooroolbark", "")):
        d = drawings["human", uid]
        m = lookup[uid]
        a, b = [m[v]["valley"]["matched"] for v in run.V]
        title = f"{NAMES.get(uid, uid)}   ·   {a} to {b} of {m[BEFORE]['valley']['marked']} marked valleys"
        local.append((title, im, roof, d, truth["valley"]))
    render(local, "mooroolbark-human.jpg")
    training()


def mapped():
    rows = saved(OUT / "mapped-drawings.json.gz")
    seal = run.old.old.read(OUT / "mapped-seal.json")
    if seal != {
        **run.identity(),
        "drawings": run.train.dev.digest(OUT / "mapped-drawings.json.gz"),
    }:
        raise ValueError("Suburb drawing changed")
    stats = Counter()
    ledger = []
    groups = {
        k: []
        for k in (
            "new closed face",
            "replaced an existing valley",
            "new open valley",
            "unchanged comparison",
        )
    }
    for r in rows:
        metric = dict(
            address=r["address"],
            scene=r["tile"],
            roof=r["id"],
            property_id=r["pfi"],
            status=r["status"],
            comparison=url(r["tile"], r["id"]),
        )
        if r["status"] == "drawn":
            adds, drops = diff(r)
            fa, fb = [len(r[v]["roofFaces"]) for v in run.V]
            a, b = [len(valley_rows(r[v])) for v in run.V]
            cat = (
                "new closed face"
                if fb > fa
                else "replaced an existing valley"
                if drops
                else "new open valley"
                if adds
                else "unchanged comparison"
            )
            stats[cat] += 1
            stats["valleysBefore"] += a
            stats["valleysAfter"] += b
            stats["facesBefore"] += fa
            stats["facesAfter"] += fb
            stats["proposedRoofs"] += bool(r["candidates"])
            stats["automaticChanges"] += bool(adds or drops)
            stats["drawn"] += 1
            metric.update(
                status=cat,
                before_valleys=a,
                after_valleys=b,
                before_faces=fa,
                after_faces=fb,
                added=len(adds),
                removed=len(drops),
                image=r["source"],
            )
            if r["ranked"]:
                groups[cat].append(r)
        ledger.append(metric)
    with (OUT / "mooroolbark-addresses.csv").open("w") as f:
        fields = [
            "address",
            "property_id",
            "scene",
            "roof",
            "status",
            "before_valleys",
            "after_valleys",
            "before_faces",
            "after_faces",
            "added",
            "removed",
            "image",
            "comparison",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(ledger, key=lambda r: r["address"]))
    sample = []
    seen = set()
    groups = {
        k: sorted(v, key=lambda r: hashlib.sha256(("endpoint-visual/" + r["id"]).encode()).digest())
        for k, v in groups.items()
    }
    while len(sample) < 18:
        before = len(sample)
        for label, grp in groups.items():
            while grp:
                r = grp.pop(0)
                if r["tile"] in seen:
                    continue
                seen.add(r["tile"])
                sample.append((label, r))
                break
            if len(sample) == 18:
                break
        if len(sample) == before:
            break
    pictures = []
    records = []
    for label, r in sample:
        uid, im, roof, _, _ = next(
            run.batch.inputs(("mapped", r["tile"], [(r["id"], r["address"], r["pfi"])]))
        )
        adds, drops = diff(r)
        pictures.append((r["address"] + "   ·   " + label, im, roof, r, None))
        records.append(
            dict(
                address=r["address"],
                roof=uid,
                scene=r["tile"],
                bucket=label,
                sourceSha256=r["source"],
                input=r["input"],
                added=adds,
                removed=drops,
                comparison=url(r["tile"], uid),
            )
        )
    for i in range(0, len(pictures), 6):
        render(pictures[i : i + 6], f"mapped-review-{i // 6 + 1}.jpg", False)
    atomic_json(OUT / "mapped-review-sample.json", records)
    atomic_json(OUT / "mapped-summary.json", dict(total=len(rows), **stats))
    print(dict(total=len(rows), **stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "mapped"))
    a = parser.parse_args()
    comparisons() if a.stage == "test" else mapped()

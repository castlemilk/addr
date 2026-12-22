"""Freeze predictions before consulting the independent survey, and audit the original false connection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from .. import boundary_ridges as model
from . import boundary_ridge_cases as cases

old, OUT, WORK = cases.old, cases.OUT, cases.WORK
sha = cases.data.sha


def draw(r):
    cv2.setNumThreads(1)
    im = cases.image(r)
    shell = model.previous.footprint(r["sourceEave"])
    g = r["g"]
    item = dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])
    before = cases.baseline(im, r)
    if "archived" in r and before != r["archived"]:
        raise ValueError("Previously shown join changed")
    lines, after = model.find(im, shell, g, r["sourceLines"], [item])
    for q in after:
        if q["incomingSlot"] >= len(lines):
            raise ValueError("Missing owner for far-side ridge")
    owned = {
        arm: [owned_lines[q["incomingSlot"]]["points"] for q in joins]
        for arm, owned_lines, joins in (
            ("before", r["sourceLines"], before),
            ("after", lines, after),
        )
    }
    return dict(
        source=r["source"],
        peer=r["peer"],
        tile=r["tile"],
        window=r["window"],
        before=before,
        after=after,
        ownedSource=owned,
        revisedSource=[
            q for i, q in enumerate(lines) if i >= len(r["sourceLines"]) or q != r["sourceLines"][i]
        ],
    )


def binding(panel):
    assets = [
        "model.json",
        "axis.npz",
        "cross.npz",
        "bearing.npz",
        "relief.npz",
        "surface.npz",
        "surface-training.json",
        "registration.json",
    ]
    if panel != "recheck":
        assets.extend([panel + "-photos.json", panel + "-roof-drawings.jsonl"])
    return dict(
        weightsAndInputs={p: sha(OUT / p) for p in assets},
        oldRun=sha(cases.data.PARENT / "manifest.json"),
        engine=sha(Path(model.__file__)),
        optics=sha(Path(model.relief.__file__)),
        evaluation=sha(Path(__file__)),
        frames=sha(Path(cases.__file__)),
        drawings=sha(OUT / panel / "drawings.jsonl"),
    )


def freeze(panel):
    roster = cases.records(panel)
    if panel == "fresh":
        seen = set()
        chips = set()
        for r in old.read(OUT / "fresh-photos.json"):
            with rasterio.open(r["sourcePath"]) as src, Image.open(r["image"]["path"]) as im:
                if not np.array_equal(
                    np.asarray(im),
                    src.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0),
                ):
                    raise ValueError("Original pixels differ")
            if sha(Path(r["image"]["path"])) != r["image"]["sha256"] or r["id"] in seen:
                raise ValueError("Photograph changed or repeated")
            seen.add(r["id"])
            chips.add(r["image"]["sha256"])
        if len(chips) != len(seen):
            raise ValueError("Duplicated original in fresh photographs")
        reg = old.read(OUT / "registration.json")
        test_cells = {r["tile"] for r in reg["fresh"]}
        for s in ("train", "dev"):
            if any(v["tile"] in test_cells or set((v["source"], v["peer"])) & seen for v in reg[s]):
                raise ValueError("Overlapping fitting and test roofs")
        for group in ("train-photos", "dev-photos", "surface-training-photos"):
            if any(
                r["id"] in seen or r["image"]["sha256"] in chips or r["spatialGroup"] in test_cells
                for r in old.read(OUT / (group + ".json"))
            ):
                raise ValueError("Fresh photo, roof or geography already used in fitting")
        if any("error" in row for row in old.corpus.records(OUT / "fresh-roof-drawings.jsonl")):
            raise ValueError("A registered roof failed independent detection")
    with ProcessPoolExecutor(6) as pool:
        drawings = list(pool.map(draw, roster, chunksize=2))
    (OUT / panel).mkdir(exist_ok=True)
    old.corpus.jsonl(OUT / panel / "drawings.jsonl", drawings)
    old.corpus.save(OUT / panel / "seal.json", binding(panel))
    print("Frozen", panel, len(drawings), "pairs", flush=True)


def score(panel):
    if old.read(OUT / panel / "seal.json") != binding(panel):
        raise ValueError("Frozen output changed")
    roster = cases.records(panel)
    draws = list(old.corpus.records(OUT / panel / "drawings.jsonl"))
    totals = {"before": Counter(), "after": Counter()}
    rows = []
    regressions = []
    repairs = []
    height_jumps = []
    for r, d in zip(roster, draws, strict=True):
        if (r["source"], r["peer"]) != (d["source"], d["peer"]):
            raise ValueError("Mismatched pairs")
        refs, surveyed = cases.reference(r)
        height_jumps.extend(
            dict(source=r["source"], peer=r["peer"], **stop) for stop in surveyed["heightConflicts"]
        )
        matches = {}
        false_js = {}
        row = dict(source=r["source"], peer=r["peer"], tile=r["tile"])
        for arm in totals:
            s, m = cases.assess(d[arm], refs, r["g"])
            totals[arm].update(s)
            row[arm] = s
            matches[arm] = m
            false_js[arm] = [j for j in range(len(d[arm])) if j not in m.values()]
            whole_join = 0
            for i, j in m.items():
                source_path = np.asarray(d["ownedSource"][arm][j]) * r["g"]
                seam_gap = np.linalg.norm(
                    source_path[d[arm][j]["incomingEnd"]]
                    - np.asarray(d[arm][j]["points"][0]) * r["g"]
                )
                if seam_gap <= 0.65 and cases.line_match_pairs(
                    [refs[i]["source"].tolist()], [source_path.tolist()]
                ):
                    whole_join += 1
            row[arm]["bothSidesMatched"] = whole_join
            totals[arm]["bothSidesMatched"] += whole_join
        marks = []
        for i, ref in enumerate(refs):
            v = dict(
                mark=ref["mark"],
                sourceMark=ref["sourceMark"],
                sourcePoints=(ref["source"] / r["g"]).round(5).tolist(),
                farPoints=(ref["peer"] / r["g"]).round(5).tolist(),
                before=matches["before"].get(i),
                after=matches["after"].get(i),
            )
            v["heightDifferenceM"] = ref["heightDifferenceM"]
            if i in matches["before"] and i not in matches["after"]:
                regressions.append((r["source"], r["peer"], i))
            if i not in matches["before"] and i in matches["after"]:
                repairs.append((r["source"], r["peer"], i))
            marks.append(v)
        row.update(reference=marks, falseJoins=false_js)
        rows.append(row)
    if panel == "recheck":
        orig = old.read(cases.data.PARENT / "fresh-context-check.json")
        if not (
            totals["before"]["misses"] == orig["missed"]
            and totals["before"]["false"] == orig["false"]
            and abs(totals["before"]["coveredM"] - orig["coveredM"]) < 1e-4
        ):
            raise ValueError("Previously published score did not reproduce")
    by_roof = {k for r in roster for k in (r["source"], r["peer"])}
    report = dict(
        pairs=len(roster),
        uniqueRoofs=len(by_roof),
        nativePhotoScaleM=0.1,
        totals=totals,
        newlyMatched=repairs,
        previouslyMatchedNowMissing=regressions,
        surveyHeightJumps=height_jumps,
    )
    old.corpus.save(OUT / panel / "per-pair.json", rows)
    old.corpus.save(OUT / panel / "scores.json", report)
    print(
        panel,
        len(roster),
        {arm: {k: round(v, 2) for k, v in tally.items()} for arm, tally in totals.items()},
        "recoveries",
        len(repairs),
        "lost",
        len(regressions),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("panel", choices=("recheck", "fresh"))
    args = p.parse_args()
    {"freeze": freeze, "score": score}[args.stage](args.panel)

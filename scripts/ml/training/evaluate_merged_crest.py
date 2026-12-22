"""Freeze both-end predictions, then independently grade original aerials and registered true stops."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from .. import merged_crest as model
from . import merged_crest_roofs as data
from .valley_span_metrics import measure

previous, old, OUT = data.previous, data.old, data.OUT
FRESH = ("fresh", "replication")


def sources(splits=FRESH):
    old_cohorts, registered = previous.inputs()
    sets = {"prior-" + k if k == "fresh" else k: v for k, v in old_cohorts.items()}
    for split in splits:
        rows = data.photos(split)
        allowed = {r["id"] for r in rows}
        registered.extend(r for r in data.enrollment(split) if r["id"] in allowed)
        sets[split] = [(data.roofs.ROLE, r) for r in rows]
    return sets, registered


def parent_rows(splits=FRESH):
    rows = {
        r["id"]: dict(
            id=r["id"],
            chip=r["chip"],
            g=r["g"],
            lines=r["after"],
            upstream=r["before"],
            mapping=r["locations"],
            edits=r["edits"],
        )
        for r in old.corpus.records(data.PARENT / "junction/drawings.jsonl")
    }
    for s in splits:
        for r in old.corpus.records(data.WORK / (s + "-parent.jsonl")):
            if r["id"] in rows:
                raise ValueError("Building repeated in confirmation")
            rows[r["id"]] = r
    return rows


def draw(job):
    cohort, k, row, b = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(k, row)
    if g != b["g"] or b["chip"] != old.roofs.source.vectors.chip(k, row):
        raise ValueError("Prediction did not use registered native frame")
    after, checks, mapping = model.refine(
        im, shell, g, b["upstream"], (b["lines"], b["edits"], b["mapping"])
    )
    return dict(
        id=row["id"],
        group=cohort,
        role=k,
        g=g,
        chip=b["chip"],
        before=b["lines"],
        after=after,
        checks=checks,
        locations=mapping,
    )


def signature():
    sha = model.whole.sha
    return dict(
        parent=sha(data.PARENT / "manifest.json"),
        code=sha(Path(model.__file__)),
        training=sha(OUT / "training.json"),
        policy=sha(OUT / "selection.json"),
        source={s: sha(OUT / (s + "-photos.json")) for s in FRESH},
        eligibility={s: sha(OUT / (s + "-eligibility.json")) for s in FRESH},
        parentDrawings={s: sha(data.WORK / (s + "-parent.jsonl")) for s in FRESH},
        predictions=sha(OUT / "drawings.jsonl"),
    )


def frozen():
    if old.read(OUT / "seal.json") != signature():
        raise ValueError("Frozen drawings or model changed")
    model.heads()
    model.policy()


def freeze():
    cohorts, _ = sources()
    bases = parent_rows()
    enrollment = old.read(data.roofs.OUT / "enrollment.json")
    ids = {r["id"] for k in ("train", "dev") for r in enrollment[k]}
    chips = {r["chip"] for k in ("train", "dev") for r in enrollment[k]}
    jobs = []
    for cohort, items in cohorts.items():
        for k, row in items:
            b = bases[row["id"]]
            if row["id"] in ids or b["chip"] in chips:
                raise ValueError("Reused roof or photo")
            ids.add(row["id"])
            chips.add(b["chip"])
            jobs.append((cohort, k, row, b))
    with ProcessPoolExecutor(6) as workers:
        pred = list(workers.map(draw, jobs, chunksize=3))
    old.corpus.jsonl(OUT / "drawings.jsonl", pred)
    old.corpus.save(OUT / "seal.json", signature())
    print("Sealed", len(pred), Counter(r["group"] for r in pred), flush=True)


def adjudicate(job):
    d, ref = job
    k, marks, complete = ref
    if k != d["role"]:
        raise ValueError("Mismatched registered reference")
    results = {}
    endsets = {}
    g = d["g"]
    paths = model.geom.base.path
    same = d["before"] == d["after"]
    for arm in ("before", "after"):
        if same and arm == "after":
            results[arm] = results["before"].copy()
            endsets[arm] = endsets["before"]
            continue
        by_type, all_ = old.earlier.ends.moves.first.score(marks, complete, d[arm], g)
        r = by_type["ridge"]
        rs = dict(
            missedRidges=r["missed"],
            falseRidges=r["confirmedFalse"],
            ridgeCoveredM=r["coveredM"],
            fullRidges=r["full"],
        )
        if complete:
            v = measure(
                [(paths(m) * g).tolist() for m in marks if m["kind"] == "ridge"],
                [(paths(m) * g).tolist() for m in d[arm] if m["kind"] == "ridge"],
            )
            rs["unsupportedRidgeM"] = v["unsupportedM"]
        _, ends = previous.test.ridge_matches(d[arm], marks, g)
        endsets[arm] = ends
        results[arm] = all_ | rs
    ext = previous.test.end_metrics(endsets["before"], endsets["after"])
    for arm in results:
        results[arm].update(ext[arm])
    return d["group"], d["id"], results


def check_pixels(reg):
    for r in reg:
        with rasterio.open(r["sourcePath"]) as src, Image.open(r["image"]["path"]) as im:
            a = src.read((1, 2, 3), window=Window(*r["window"]))
            if not np.array_equal(np.moveaxis(a, 0, 2), np.asarray(im.convert("RGB"))):
                raise ValueError("Native RGB window changed")


def flagged(drawings, refs, images, directory):
    past = old.read(data.PARENT / "junction/rechecks.json")
    rows = []
    native = parent_rows()
    for t in past["trials"]:
        key = t["id"]
        d = drawings[key]
        slot = t["afterSlot"]
        g = d["g"]
        p = np.asarray(t["targetPixels"])
        _, marks, _ = refs[key]
        ref = model.geom.base.path(marks[t["referenceMark"]])
        direction = model.unit(ref[t["referenceEnd"]] - ref[1 - t["referenceEnd"]])
        before = model.geom.base.path(d["before"][slot])
        end = int((before @ direction).argmax())
        if abs(np.linalg.norm(before[end] - p) * g - t["afterErrorM"]) > 0.01:
            raise ValueError("Frozen previous endpoint did not replay")
        k, row = images[key]
        im, outline, _ = old.fit.field.photo_roof(k, row)
        frame = model.Frame(im, outline, g)
        b = native[key]
        group = model.original_members(
            b["upstream"], {int(k): v for k, v in b["mapping"].items()}, g
        )[slot]
        opts = frame.candidates(d["before"], slot, end, group)
        best = (
            float(np.min(np.linalg.norm(opts.points - p * g, axis=1)))
            if opts is not None
            else float(np.linalg.norm(before[end] - p) * g)
        )
        outslot = d.get("parentLocations", {}).get(str(slot), slot)
        after = model.geom.base.path(d["after"][outslot])
        final_end = int((after @ direction).argmax())
        err = np.linalg.norm(after[final_end] - p) * g
        labels = {}
        for arm in ("before", "after"):
            mapping, _ = previous.test.ridge_matches(d[arm], marks, g)
            matched = next((i for i, v in mapping.items() if v == t["referenceMark"]), None)
            labels[arm] = (
                None
                if matched is None
                else float(
                    np.linalg.norm(
                        previous.previous.audit.directed_tip(
                            model.geom.base.path(d[arm][matched]), direction
                        )
                        - p
                    )
                    * g
                )
            )
        rows.append(
            dict(
                id=key,
                sourceSlot=t["slot"],
                outputSlot=outslot,
                previousOutputSlot=slot,
                end=final_end,
                stop=t["stop"],
                mark=t["referenceMark"],
                markEnd=t["referenceEnd"],
                targetPixels=p.tolist(),
                category=(
                    "previously-correct"
                    if t["afterErrorM"] <= 0.5
                    else "skipped"
                    if t["nearestCandidateM"] <= 0.5
                    else "no-candidate"
                ),
                originalNearestM=t["nearestCandidateM"],
                currentNearestM=best,
                beforeM=t["afterErrorM"],
                afterM=float(err),
                independentlyMatched=labels,
                afterPixels=after[final_end].tolist(),
            )
        )
    groups = {}
    for name in ("skipped", "previously-correct", "no-candidate"):
        r = [x for x in rows if x["category"] == name]
        unique = {(x["id"], x["mark"], x["markEnd"]): x for x in r}.values()
        groups[name] = dict(
            endpointTrials=len(r),
            candidates=sum(x["currentNearestM"] <= 0.5 for x in r),
            before=sum(x["beforeM"] <= 0.5 for x in r),
            after=sum(x["afterM"] <= 0.5 for x in r),
            distinct=len(unique),
            distinctMatched={
                arm: sum(
                    x["independentlyMatched"][arm] is not None
                    and x["independentlyMatched"][arm] <= 0.5
                    for x in unique
                )
                for arm in ("before", "after")
            },
        )
    if groups["skipped"]["endpointTrials"] != 18:
        raise ValueError("Skipped panel changed")
    old.corpus.save(directory / "skipped-ends.json", dict(summary=groups, trials=rows))


def focus(drawings, refs, registered, directory):
    source = next(
        v
        for v in old.read(data.PARENT / "junction/length-audit.json")["newOvershoots"]
        if v["group"] == previous.GROUP
    )
    uid = source["id"]
    d = drawings[uid]
    g = d["g"]
    previous_slot = source["afterSlot"]
    slot = d.get("parentLocations", {}).get(str(previous_slot), previous_slot)
    ref = model.geom.base.path(refs[uid][1][source["mark"]])
    observed = np.asarray(source["survey"])
    if not np.allclose(ref, observed, atol=1e-4):
        raise ValueError("Stop changed in original survey")
    v = model.unit(ref[1] - ref[0])

    def describe(line):
        p = model.geom.base.path(line)
        if (p[1] - p[0]) @ v < 0:
            p = p[::-1]
        return dict(
            pointsNorthSouth=p.tolist(),
            errorM=(np.linalg.norm(p - ref, axis=1) * g).tolist(),
            signedBeyondM=[float(-(p[0] - ref[0]) @ v * g), float((p[1] - ref[1]) @ v * g)],
            lengthM=float(np.linalg.norm(p[1] - p[0]) * g),
        )

    before = describe(d["before"][previous_slot])
    after = describe(d["after"][slot])
    if abs(before["signedBeyondM"][1] - source["afterSignedM"]) > 0.001:
        raise ValueError("Expected overrun not reproduced")
    actual = d["after"][slot]
    p = model.geom.base.path(actual).copy()
    south = int((p @ v).argmax())
    p[south] = ref[1]
    fixed = dict(
        kind="ridge",
        points=p.tolist(),
        source="registered Swiss roof survey, southern stop",
        modelSlot=slot,
    )
    row = next(r for r in registered if r["id"] == uid)
    old.corpus.save(
        directory / "true-stop.json",
        dict(
            id=uid,
            afterSlot=slot,
            metresPerPixel=g,
            sourceImage=row["image"],
            eave=row["eave"],
            surveyPixels=ref.tolist(),
            before=before,
            automatic=after,
            beforeLine=d["before"][previous_slot],
            automaticLine=actual,
            surveyCorrectedLine=fixed,
            surveyCorrected=describe(fixed),
            reviewedDrawing=[fixed if j == slot else line for j, line in enumerate(d["after"])],
            automatedChecks=next((e for e in d["checks"] if e["outputSlot"] == slot), None),
            scoredArm="automatic",
            correction="Only the southern tip is snapped to the registered survey. Keep the opposite model endpoint.",
        ),
    )


def score(directory=OUT, splits=FRESH, verify=frozen):
    verify()
    sets, reg = sources(splits)
    freshids = {r["id"] for s in splits for _, r in sets[s]}
    newreg = [r for r in reg if r["id"] in freshids]
    check_pixels(newreg)
    extra = previous.previous.survey_refs(reg)
    images = {r["id"]: (k, r) for group in sets.values() for k, r in group}
    refs = (
        previous.roofs.parent.roofs.parent.judge.references(
            [v for k, v in images.items() if k not in extra]
        )
        | extra
    )
    drawings = {d["id"]: d for d in old.corpus.records(directory / "drawings.jsonl")}
    jobs = [(d, refs[uid]) for uid, d in drawings.items()]
    with ProcessPoolExecutor(5) as pool:
        scores = list(pool.map(adjudicate, jobs, chunksize=3))
    aggregates = defaultdict(lambda: defaultdict(Counter))
    counts = Counter()
    merges = Counter()
    moved = Counter()
    rows = []
    for group, uid, metrics in scores:
        d = drawings[uid]
        groups = [group, "all-fresh"] if group in splits else [group]
        if group in FRESH:
            groups.append("first-537")
        for name in groups:
            counts[name] += 1
            for arm, measures in metrics.items():
                aggregates[name][arm].update(measures)
            for q in d["checks"]:
                merges[name] += int(q["mergedFragments"] > 1)
                moved[name] += sum(
                    not np.allclose(e["previous"], e["selected"], atol=1e-5) for e in q["ends"]
                )
        for arm, v in metrics.items():
            rows.append(dict(group=group, id=uid, arm=arm, **v))
    header = list(dict.fromkeys(k for row in rows for k in row))
    with (directory / "per-roof.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    old.corpus.save(
        directory / "scores.json",
        dict(
            roofs=dict(counts),
            pixelVerified=len(newreg),
            naturalMergedCrests=dict(merges),
            changedTerminals=dict(moved),
            metrics=aggregates,
        ),
    )
    focus(drawings, refs, reg, directory)
    flagged(drawings, refs, images, directory)
    for key in ("all-fresh", "mooroolbark"):
        print(
            key,
            {
                a: {
                    k: round(v[k], 3)
                    for k in (
                        "missed",
                        "confirmedFalse",
                        "coveredM",
                        "overshootCount",
                        "shortCount",
                    )
                }
                for a, v in aggregates[key].items()
            },
            flush=True,
        )
    print("Skipped", old.read(directory / "skipped-ends.json")["summary"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    {"freeze": freeze, "score": score}[p.parse_args().stage]()

"""Account for the eight new Thun errors and independently test step recognition."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import roof_drainage_seams as model
from .. import stepped_roof
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..small_roof_elbows import probabilities
from .audit_raised_valleys import ARCHIVE, REPORT, WORK
from .drainage_roof_samples import photographs
from .score_drainage_seams import FRESH, code, inputs, refs, summary
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write


def check_locks():
    manifest = read(REPORT / "model-freeze.json")
    for split in (*FRESH, "replay84"):
        seal = read(REPORT / (split + "-seal.json"))
        assert all(seal[key] == manifest[key] == value for key, value in code().items())
        assert seal["predictions"] == digest(WORK / split / "frozen.json")


def known_seams(job):
    """Test both classifiers on exactly the same independently measured paths."""
    cv2.setNumThreads(1)
    split, row, seams = job
    counts = np.zeros((3, 3), int)
    if not seams:
        return counts
    points = np.asarray([p for p, _ in seams])
    actual = np.asarray([y for _, y in seams])
    im, views = photographs(WORK / split, row)
    outline = shell(row)
    g = row["g"]
    v2 = read(stepped_roof.WEIGHTS.with_suffix(".json"))
    s, v = stepped_roof.seam_scores(im, outline, g, points, views=views).T
    old = (s >= v2["stepThreshold"]) & (v <= v2["maxValley"])
    heads, card = model.registered()
    features = model.optical((im, *views), outline, g, points)
    s, v = [probabilities(features, heads[k]) for k in ("step", "valley")]
    policy = card["policy"]
    new = (s >= policy["step"]) & (v <= policy["stepValleyMax"])
    for i, keep in enumerate((np.ones(len(actual), bool), old, new)):
        counts[i] = np.bincount(actual[keep], minlength=3)
    return counts


def step_scores(splits=FRESH, name="fresh-step-classification.json"):
    output = {}
    for split in splits:
        truth = refs(split)
        jobs = [(split, r, truth[r["id"]]["seams"]) for r in inputs(split)]
        with ProcessPoolExecutor(max_workers=4) as pool:
            counts = sum(pool.map(known_seams, jobs, chunksize=3))
        output[split] = counts
    output["all"] = sum(output.values())
    write(
        REPORT / name,
        {
            split: {
                col: dict(zip(("other", "valley", "step"), row.tolist(), strict=True))
                for col, row in zip(
                    ("surveyed", "beforeCalledStep", "afterCalledStep"), counts, strict=True
                )
            }
            for split, counts in output.items()
        },
    )


def unresolved_valleys(splits=FRESH, release=False):
    """Find remaining misses that a change of seam classification could actually recover."""
    result = {}
    for split in splits:
        truth = refs(split)
        folder = WORK / split
        frozen = read(folder / ("review-predictions.json" if release else "frozen.json"))
        failures = []
        for row in inputs(split):
            uid, g = row["id"], row["g"]
            marked = (np.asarray(truth[uid]["valleys"]) * g).tolist()
            if not marked:
                continue
            shown = [(np.asarray(p) * (2 * g)).tolist() for p in frozen[uid]["after"]]
            matched = {i for i, _ in line_match_pairs(marked, shown)}
            graph = read(folder / "graphs" / (uid + ".json"))["graph"]
            paths = [np.asarray(q["points"]) * (2 * g) for q, _ in model.candidates(graph, 2 * g)]
            for i, target in enumerate(marked):
                if i in matched:
                    continue
                available = bool(line_match_pairs([target], paths))
                failures.append(dict(id=uid, surveyIndex=i, eligibleSingleSpan=available))
        result[split] = dict(
            missed=len(failures),
            withEligibleSpan=sum(f["eligibleSingleSpan"] for f in failures),
            withoutEligibleSpan=sum(not f["eligibleSingleSpan"] for f in failures),
            cases=failures,
        )
    write(REPORT / ("review-remaining-misses.json" if release else "remaining-misses.json"), result)


def release_totals(confirm):
    scorecards = {
        s: read(REPORT / (s + "-review-scores.json")) for s in ("replay84", *FRESH, confirm)
    }
    panels = {
        "Thun replay": ("replay84",),
        "Three-town selection": FRESH,
        "Independent confirmation": (confirm,),
        "All fresh roofs": (*FRESH, confirm),
    }
    results = {}
    for name, splits in panels.items():
        rows = [r for split in splits for r in scorecards[split]]
        results[name] = {
            "splits": splits,
            "roofs": len(rows),
            "elbowsKept": sum(r["eave"]["hits"] for r in rows),
            "surveyedElbows": sum(r["eave"]["marked"] for r in rows),
            **{mode: summary([r[mode] for r in rows]) for mode in ("before", "after")},
            "falseByRoofGroup": {
                group: {
                    m: sum(r[m]["false"] for r in rows if r["group"] == group)
                    for m in ("before", "after")
                }
                for group in sorted({r["group"] for r in rows})
            },
        }
    write(REPORT / "comparison-totals.json", results)


def audit_outcomes(release=False):
    audit = read(REPORT / "84-line-audit.json")
    trial = WORK / "replay84"
    truth = refs("replay84")
    cases = {r["id"]: r for r in inputs("replay84")}
    details = []
    for record in (a for a in audit if a["change"] == "introduced"):
        uid = record["building"]
        g = cases[uid]["g"]
        old = read(trial / "graphs" / (uid + ".json"))["graph"]
        original = [q for q in old["lines"] if q["kind"] == "valley"][record["lineIndex"]]
        new = read(trial / ("review-after" if release else "after") / (uid + ".json"))
        valleys = [q for q in new["lines"] if q["kind"] == "valley"]
        pairs = line_match_pairs(
            (np.array(truth[uid]["valleys"]) * g).tolist(),
            [(np.array(q["points"]) * (2 * g)).tolist() for q in valleys],
        )
        matches = {j: i for i, j in pairs}
        result = {}
        for j, q in enumerate(valleys):
            spans = q.get("faceSpans", [q])
            if any(s["id"] == original["id"] for s in spans):
                result = dict(
                    action="joined" if len(spans) > 1 else "retained",
                    drawing=q["id"],
                    matchedSurveyValley=matches.get(j),
                )
                break
        if not result:
            reviewed = next(q for q in new["visibleSeams"] if q["id"] == original["id"])
            result = dict(
                action=reviewed["drainageAssessment"], drawing=None, matchedSurveyValley=None
            )
        details.append({**record, "segment": original["id"], **result})
    write(
        REPORT / ("84-review-dispositions.json" if release else "84-line-dispositions.json"),
        details,
    )
    return sorted({r["building"] for r in details})


def comparison(uids, release=False, split="replay84"):
    truth = refs(split)
    photos = ARCHIVE / "confirmation" if split == "replay84" else WORK / split
    all_scores = {
        r["id"]: r
        for r in read(REPORT / (split + ("-review-scores.json" if release else "-scores.json")))
    }
    frozen = read(WORK / split / ("review-predictions.json" if release else "frozen.json"))
    width, height, pad = 260, 228, 12
    canvas = Image.new("RGB", (pad + 4 * (width + pad), 90 + len(uids) * (height + 48)), "#f4f3ec")
    context = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    context.text(
        (pad, 9),
        "Thun  |  The two roofs behind the increase in false valleys"
        if split == "replay84"
        else "Winterthur  |  A line extension that lost a survey match",
        font=ImageFont.load_default(size=24),
        fill="#152e33",
    )
    drawing = "Review model  ·  v3.1" if release else "Trial model  ·  v3"
    for i, name in enumerate(
        ("Original aerial", "Previous model  ·  v2", drawing, "Surveyed valleys")
    ):
        context.text((pad + i * (width + pad), 48), name, font=font, fill="#152e33")
    for row, uid in enumerate(uids):
        image = Image.open(photos / (uid + ".png")).convert("RGB")
        t = truth[uid]
        pred = frozen[uid]
        paths = [
            [],
            [np.asarray(q) * 2 for q in pred["before"]],
            [np.asarray(q) * 2 for q in pred["after"]],
            t["valleys"],
        ]
        ring = np.asarray(t["ring"])
        low = np.maximum([0, 0], np.floor(ring.min(axis=0) - 11))
        high = np.minimum(image.size, np.ceil(ring.max(axis=0) + 11))
        crop = image.crop((*low.astype(int), *high.astype(int)))
        factor = min(width / crop.width, height / crop.height)
        actual = (round(crop.width * factor), round(crop.height * factor))
        y = 73 + row * (height + 48)
        for i, lines in enumerate(paths):
            panel = crop.resize(actual, Image.Resampling.BICUBIC)
            draw = ImageDraw.Draw(panel)
            for line in lines:
                pts = [
                    tuple(q) for q in (np.asarray(line) - low) * (np.asarray(actual) / crop.size)
                ]
                colour = "#90f6ed" if i < 3 else "#ffdb64"
                draw.line(pts, fill="#173033", width=5)
                draw.line(pts, fill=colour, width=2)
                for x, py in (pts[0], pts[-1]):
                    draw.ellipse(
                        (x - 2.5, py - 2.5, x + 2.5, py + 2.5), fill=colour, outline="#173033"
                    )
            x = pad + i * (width + pad)
            canvas.paste(panel, (x + (width - actual[0]) // 2, y + (height - actual[1]) // 2))
            if i in (1, 2):
                score = all_scores[uid][("before", "after")[i - 1]]
                caption = f"{score['false']} false  ·  {score['matched']} matched"
            else:
                caption = (
                    uid[3:11]
                    if i == 0
                    else f"{len(lines)} surveyed {'valley' if len(lines) == 1 else 'valleys'}"
                )
            context.text((x, y + height + 5), caption, font=small, fill="#152e33")
    context.text(
        (pad, canvas.height - 22),
        "Dots mark line endpoints. Aerials and surveyed roof geometry © swisstopo.",
        font=small,
        fill="#395357",
    )
    name = "review-comparison.jpg" if release else "valley-comparison.jpg"
    canvas.save(REPORT / (name if split == "replay84" else split + "-lost-match.jpg"), quality=92)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", action="store_true")
    args = p.parse_args()
    check_locks()
    comparison(audit_outcomes(args.release), args.release)
    if args.release:
        from .score_review_drainage import CONFIRM, lock

        for split in ("replay84", *FRESH, CONFIRM):
            seal = read(REPORT / (split + "-review-seal.json"))
            assert seal["model"] == lock() and seal["predictions"] == digest(
                WORK / split / "review-predictions.json"
            )
        regressions = [
            r["id"]
            for r in read(REPORT / (CONFIRM + "-review-scores.json"))
            if r["after"]["missed"] > r["before"]["missed"]
        ]
        if regressions:
            comparison(regressions, True, CONFIRM)
        unresolved_valleys((*FRESH, CONFIRM), release=True)
        step_scores((CONFIRM,), name="confirmation-step-classification.json")
        release_totals(CONFIRM)
    else:
        unresolved_valleys()
        step_scores()

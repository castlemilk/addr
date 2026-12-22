"""Publish the paired measurements, the long-ridge diagnostic and source-aligned comparisons."""

import csv
from urllib.parse import urlencode

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString

from .. import roof_wing_extension as extension
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..scene_training import atomic_json
from . import audit_roof_face_candidates as local
from . import evaluate_wing_axes as experiment
from .prepare_parallel_folds import saved
from .report_roof_faces import NAMES

OUT = experiment.OUT
VERSIONS = experiment.VERSIONS
TARGET = "37ff5c02f77869d5"


def url(row, review=False, *, mode="wingaxes"):
    params = dict(
        scene=row["scene"],
        object=row["id"],
        layer="model",
        valleys=mode,
        frame="all",
        lots="all",
        status="all",
    )
    if review:
        params["crestReview"] = "1"
    return "http://127.0.0.1:3008/scenes?" + urlencode(params)


def long_ridge():
    rows = experiment.drawings()
    uid, im, roof, g, refs = next(
        r for r in local.references(("human", "Mooroolbark", "")) if r[0] == TARGET
    )
    draw = rows["human", "Mooroolbark", uid]
    truth = max(refs["ridge"], key=lambda p: LineString(p).length)
    tv = (np.asarray(truth) * g).tolist()
    vals = {"humanLengthM": LineString(tv).length}

    def judge(items):
        if not items:
            return dict(lengthCoveredM=0, matched=False)
        metrics = coverage([tv], [(np.asarray(o["points"]) * g).tolist() for o in items])
        return dict(
            lengthCoveredM=round(metrics["human"]["matchedM"], 3),
            matched=bool(experiment.compare("ridge", [truth], items, g)),
        )

    for v in VERSIONS:
        vals[v] = judge([o for o in draw[v]["lines"] if o["kind"] == "ridge"])
    review = [o for o in draw["v33"]["wingReview"] if o["kind"] == "ridge"]
    vals["review"] = judge(review)
    opts = extension.candidates(im, roof, g, draw[VERSIONS[0]])
    scores = experiment.model.probabilities(
        np.asarray([o["x"] for o in opts]), experiment.model.config()[0]["fullRidge"]
    )
    tests = []
    for j, p in enumerate(opts):
        if experiment.compare("ridge", [truth], [p], g):
            tests.append((judge([p])["lengthCoveredM"], scores[j], j))
    best = max(tests, default=None)
    candidate = opts[best[2]] if best else None
    vals["geometricCandidate"] = judge([candidate] if candidate else [])
    if candidate:
        p = np.asarray(candidate["points"]) * g
        t = np.asarray(tv)
        dist = np.linalg.norm(p - t, axis=1)
        alt = np.linalg.norm(p[::-1] - t, axis=1)
        vals["geometricCandidate"].update(
            candidateLengthM=round(float(np.linalg.norm(p[1] - p[0])), 3),
            endpointErrorsM=np.round(alt if alt.sum() < dist.sum() else dist, 3).tolist(),
            matchesAmongAllFullSpans=len(tests),
            fullSpanAlternatives=len(opts),
        )
    vals["humanLengthM"] = round(vals["humanLengthM"], 3)
    atomic_json(OUT / "29-cambridge-ridge.json", vals)
    return vals, (im, roof, truth, draw, candidate)


def image(data, vals):
    im, roof, truth, draw, candidate = data
    W, H = 346, 305
    names = [
        "Earlier automatic drawing",
        "New automatic drawing",
        "Best matching candidate",
        "Human-marked ridge",
    ]
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 19)
    img = Image.new("RGB", (4 * W, 410), "#f6f5ef")
    painter = ImageDraw.Draw(img)
    painter.text((12, 8), "29 Cambridge Road", fill="#18342c", font=bold)
    painter.text(
        (12, 34), f"Long ridge reference  {vals['humanLengthM']:.1f} m", fill="#324941", font=font
    )
    left, top, right, bottom = roof.bounds
    cx, cy = (left + right) / 2, (top + bottom) / 2
    step = max((right - left + 12) / (W - 5), (bottom - top + 12) / H)
    origin = np.array([cx - W * step / 2, cy - H * step / 2])

    def pts(q):
        return [tuple((a - origin) / step) for a in np.asarray(q)]

    colors = {"ridge": "#6cfbb0", "valley": "#efaeff", "hip": "#64dfef"}
    for i, name in enumerate(names):
        thumb = im.transform(
            (W, H),
            Image.Transform.AFFINE,
            (step, 0, origin[0], 0, step, origin[1]),
            resample=Image.Resampling.BICUBIC,
        ).convert("RGB")
        d = ImageDraw.Draw(thumb)
        if i < 2:
            for line in draw[VERSIONS[i]]["lines"]:
                d.line(pts(line["points"]), fill=colors[line["kind"]], width=2)
        elif i == 2 and candidate:
            d.line(pts(candidate["points"]), fill="#ffbf57", width=3)
        elif i == 3:
            d.line(pts(truth), fill="#f9f4e0", width=3)
        img.paste(thumb, (i * W, 85))
        painter.text((i * W + 10, 60), name, font=font, fill="#142e28")
    painter.text(
        (10, 391),
        "Green ridges   ·   Purple valleys   ·   Cyan hips   ·   Amber candidate chosen after comparison with the human mark",
        font=font,
        fill="#30443c",
    )
    img.save(OUT / "29-cambridge.jpg", quality=93)


def cell(s, m):
    return "ungraded" if s.get(m) is None else str(s[m])


def report():
    results = experiment.old.read(OUT / "results.json")["panels"]
    rows = saved(OUT / "per-roof.json.gz")
    training = experiment.old.read(OUT / "training.json")
    localrows = [r for r in rows if r["panel"] == "human"]
    vals, data = long_ridge()
    image(data, vals)
    title = {
        "human Mooroolbark": "Mooroolbark human edits",
        "new Bern": "New Bern-area survey",
        "new Christchurch": "New Christchurch laser check",
        "confirmation Bern": "Previous Bern-area survey",
        "confirmation Christchurch": "Previous Christchurch laser check",
    }
    output = [
        "# Whole-wing roof comparison",
        "",
        f"The paired test compares v32.1 and v33 on {len(rows)} roofs. The selectors learned from {len(training['roster']['train']):,} buildings. Their acceptance levels were set on {len(training['roster']['validation']):,} separate buildings. Each version received the same aerial and footprint, including courtyard holes.",
        "",
        "## Automatic geometry",
        "",
        "Each fold can match one reference. The direction tolerance is 10°, the distance tolerance is 0.5 m, and at least half of each line must overlap. Covered length also credits partial traces. Each pair reads v32.1 → v33.",
        "",
        "| Reference | Type | Marks | Misses | Confirmed false | Unconfirmed | Length covered |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    with (OUT / "per-roof.csv").open("w") as f:
        csvout = csv.writer(f)
        csvout.writerow(
            (
                "panel",
                "region",
                "roof",
                "version",
                "type",
                "marked",
                "matched",
                "missed",
                "confirmed_false_or_extra",
                "unconfirmed",
                "marked_m",
                "covered_m",
                "drawn",
            )
        )
        for r in rows:
            for v in VERSIONS:
                for k, rec in r[v].items():
                    csvout.writerow(
                        (
                            r["panel"],
                            r["region"],
                            r["id"],
                            v,
                            k,
                            rec["marked"],
                            rec["matched"],
                            rec["missed"],
                            rec.get("contradicted", rec.get("extra")),
                            rec.get("unconfirmed"),
                            rec.get("markedM"),
                            rec.get("coveredM"),
                            rec.get("drawn"),
                        )
                    )
    for key, name in title.items():
        block = results[key]
        for k in ("ridge", "valley", "hip", "apex", "faces"):
            if k not in block[VERSIONS[0]]:
                continue
            a, b = [block[v][k] for v in VERSIONS]
            wrong = "extra" if k == "faces" else "contradicted"
            length = (
                f"{a['coveredM']:.1f} → {b['coveredM']:.1f} / {a['markedM']:.1f} m"
                if "markedM" in a
                else "—"
            )
            output.append(
                f"| {name} ({block['roofs']}) | {k} | {a['marked']} | {a['missed']} → {b['missed']} | {cell(a, wrong)} → {cell(b, wrong)} | {cell(a, 'unconfirmed')} → {cell(b, 'unconfirmed')} | {length} |"
            )
    output.extend(
        [
            "",
            "The Swiss surveys cover roof folds, high points and contiguous planes of at least 2 m². A face match needs 50% intersection over union. Five of the six local drawings cover only part of a roof. Local apex references are shared ridge and hip junctions. Unconfirmed lines on partial local and laser references have no established type. Christchurch has no complete face or summit reference.",
            "",
            "## Complete roof diagrams",
            "",
        ]
    )
    for k in ("new Bern", "confirmation Bern"):
        group = results[k]
        exact = group["complete"]
        a, b = [exact[v] for v in VERSIONS]
        output.append(
            f"On the {group['roofs']} roofs in the {title[k]}, {a['all']} → {b['all']} matched every face, ridge, hip, valley and apex with zero extras. Among {exact['valleyRoofs']} roofs with surveyed valleys, the count was {a['withValleys']} → {b['withValleys']}."
        )
        output.append("")
    output.extend(
        [
            "## Mooroolbark drawings",
            "",
            "| Roof | Ridge matches | Valley matches | Apex matches | Face matches |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in localrows:
        cells = [f"[{NAMES[row['id']]}]({url(row)})"]
        for k in ("ridge", "valley", "apex", "faces"):
            a, b = [row[v][k] for v in VERSIONS]
            cells.append(f"{a['matched']} → {b['matched']} / {b['marked']}")
        output.append("| " + " | ".join(cells) + " |")
    output.extend(
        [
            "",
            "![Whole-wing ridge, both automatic drawings, diagnostic candidate and human drawing](29-cambridge.jpg)",
            "",
            f"At 29 Cambridge Road the longest marked ridge is {vals['humanLengthM']:.1f} m. The automatic drawing covers {vals[VERSIONS[0]]['lengthCoveredM']:.1f} → {vals['v33']['lengthCoveredM']:.1f} m of it. The highest-coverage full-span candidate that meets the one-to-one tolerance covers {vals['geometricCandidate']['lengthCoveredM']:.1f} m. The amber panel uses the human reference to illustrate candidate generation. The review overlay displays candidates chosen by the model.",
            "",
            "## Review suggestions",
            "",
            "Additional matches count only references still missed by the automatic drawing. The review count includes every suggestion shown, including unverified suggestions.",
            "",
            "| Reference | Ridge matches / shown | Valley matches / shown | Apex matches / shown |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, name in title.items():
        review = results[key]["review"]
        output.append(
            "| "
            + name
            + " | "
            + " | ".join(
                f"{review[k]['additionalMatches']} / {review[k]['shown']}"
                if k in review
                else "ungraded"
                for k in ("ridge", "valley", "apex")
            )
            + " |"
        )
    output.extend(
        [
            "",
            "## Reproduce",
            "",
            "Prepare the regional reservations with `roof_wing_roster`, then run `collect_wing_axes development`, `wing_endpoint_labels`, `train_wing_axes`, and `train_wing_extension prepare` and `fit` under `scripts.ml.training`. Run `evaluate_wing_axes seal` before `later` and `score`. `report_wing_axes` regenerates this report.",
            "",
            "[Per-roof measurements](per-roof.csv) · [Full-ridge measurements](29-cambridge-ridge.json) · [Model acceptance](training.json) · [Full-span training](extension-training.json) · [Frozen drawings](drawing-seal.json) · [Swiss survey and imagery](bern.json) · [Christchurch imagery](christchurch.json) · [Verification flight](verification-flight.json)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(output) + "\n")


if __name__ == "__main__":
    report()

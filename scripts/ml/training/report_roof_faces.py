"""Publish the reviewed measurements and source-aligned overlays for the roof-face release."""

import csv
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import confirm_roof_faces as run
from .prepare_parallel_folds import saved

OUT = run.OUT
BEFORE, AFTER = "v31", "v32.1"
COL = {"ridge": "#60e699", "hip": "#54d6f0", "valley": "#dc9dff"}
NAMES = {
    "4fa078ff5ac6a8d4": "7 Greenville Street",
    "37ff5c02f77869d5": "29 Cambridge Road",
    "0ead4a2d63f58042": "24 Cambridge Road",
    "267b0570989eeeb5": "Unit 4, 29 Cambridge Road",
    "a1622e674e939083": "Mooroolbark tile 118443/80412, roof a1622",
    "19e7744ed31b7627": "Mooroolbark tile 118443/80412, roof 19e77",
}


def group(rows, v, kind):
    data = [r[v][kind] for r in rows if kind in r[v]]
    if not data:
        return {}
    return {
        k: sum(a[k] for a in data) if all(a.get(k) is not None for a in data) else None
        for k in data[0]
    }


def whole_roof(row, version):
    layer = row[version]
    return layer["faces"]["allAt50"] and all(
        layer[k]["missed"] == 0 and layer[k]["contradicted"] == 0
        for k in (*run.model.trial.KINDS, "apex")
    )


def overlay():
    from shapely.geometry import Polygon

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
        small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except OSError:
        font = ImageFont.load_default(size=17)
        small = ImageFont.load_default(size=14)
    W, H = 368, 240
    pic = Image.new("RGB", (W * 3, 86 + 3 * (H + 37) + 36), "#142329")
    draw = ImageDraw.Draw(pic)
    draw.text((12, 10), "Mooroolbark roof segments", fill="white", font=font)
    for j, (text, col) in enumerate(
        [
            ("Ridge", COL["ridge"]),
            ("Hip", COL["hip"]),
            ("Valley", COL["valley"]),
            ("Apex", "#ffd252"),
            ("Unclassified boundary", "#e4e4de"),
        ]
    ):
        x = [12, 120, 204, 294, 393][j]
        if j == 3:
            draw.ellipse((x, 40, x + 8, 48), fill=col)
        else:
            draw.line((x, 45, x + 19, 45), fill=col, width=2)
        draw.text((x + 25, 35), text, fill=col, font=small)
    for j, title in enumerate(
        ("Earlier automatic drawing", "New automatic drawing and faces", "Human-marked folds")
    ):
        draw.text((j * W + 10, 65), title, fill="white", font=font)
    rows = list(run.old.human.human_cases(Path("data")))
    for index, uid in enumerate(("0ead4a2d63f58042", "37ff5c02f77869d5", "4fa078ff5ac6a8d4")):
        _, scene, obj, marks, _, im = next(r for r in rows if r[2]["id"] == uid)
        r = run.draws()["human", "Mooroolbark", uid]
        new = r["v32_1"]
        graph = dict(
            lines=[
                dict(kind=k, points=(np.c_[p, [1, 1]] @ scene["meters_to_pixel"]).tolist())
                for k, p in marks
            ],
            apexes=[],
        )
        lo = np.asarray(Polygon(obj["ring"]).bounds[:2]) - 5
        hi = np.asarray(Polygon(obj["ring"]).bounds[2:]) + 5
        ratio = min((W - 10) / (hi[0] - lo[0]), (H - 10) / (hi[1] - lo[1]))
        lo -= (np.array([W, H]) / ratio - (hi - lo)) / 2

        def xy(p, lo=lo, ratio=ratio):
            return tuple((np.asarray(p) - lo) * ratio)

        y0 = 86 + index * (H + 37)
        draw.text((10, y0 + 7), NAMES[uid], font=font, fill="white")
        for j, layer in enumerate((r["v31"], new, graph)):
            thumb = im.transform(
                (W, H),
                Image.Transform.AFFINE,
                (1 / ratio, 0, lo[0], 0, 1 / ratio, lo[1]),
                resample=Image.Resampling.BICUBIC,
            ).convert("RGBA")
            over = Image.new("RGBA", thumb.size)
            d = ImageDraw.Draw(over)
            for q, f in enumerate(layer.get("roofFaces", [])):
                d.polygon(
                    [xy(v) for v in f["ring"]],
                    fill=[
                        (94, 165, 215, 42),
                        (233, 170, 84, 38),
                        (121, 202, 122, 42),
                        (163, 129, 203, 42),
                    ][q % 4],
                )
                for h in f["holes"]:
                    d.polygon([xy(v) for v in h], fill=(0, 0, 0, 0))
            thumb = Image.alpha_composite(thumb, over)
            d = ImageDraw.Draw(thumb)
            for line in layer.get("visibleSeams", []):
                a, b = map(np.array, map(xy, line["points"]))
                steps = max(1, int(np.linalg.norm(b - a) / 6))
                for n in range(0, steps, 2):
                    d.line(
                        [
                            tuple(a + (b - a) * n / steps),
                            tuple(a + (b - a) * min(n + 1, steps) / steps),
                        ],
                        fill="#d6d6cf",
                        width=1,
                    )
            for line in layer["lines"]:
                d.line([xy(p) for p in line["points"]], fill=COL[line["kind"]], width=2)
            for pt in layer["apexes"]:
                x, y = xy(pt["point"])
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ffd252", outline="#39331c", width=1)
            pic.paste(thumb.convert("RGB"), (j * W, y0 + 32))
    draw.text(
        (12, pic.height - 25),
        "All three columns use the same original aerial and coordinate frame. Human drawings have no independent apex-point labels.",
        font=small,
        fill="white",
    )
    pic.save(OUT / "mooroolbark-comparison.jpg", quality=91)


def publish():
    rows = saved(OUT / "per-roof.json.gz")
    bundle = run.old.read(OUT / "training.json")
    train = run.old.read(run.first.OUT / "training.json")
    panels = {
        "Mooroolbark human edits": [r for r in rows if r["panel"] == "human"],
        "Earlier 243-roof benchmark": [r for r in rows if r["panel"] == "replay"],
        "First 43-roof trial": [r for r in rows if r["panel"] == "fresh"],
        "Unseen confirmation roofs": [r for r in rows if r["panel"] == "confirmation"],
    }

    def counts(m, k):
        return "unlabelled" if m.get(k) is None else f"{m[k]:,}"

    complete = [r for r in panels["Unseen confirmation roofs"] if r["region"] == "Bern"]
    valley_roofs = [r for r in complete if r[AFTER]["valley"]["marked"] > 0]
    doc = [
        "# Automatic roof segments",
        "",
        f"The release fits shared roof faces to the original aerial. The dense network learned surface slope, relative height, ridges, hips, valleys and summit points on {len(train['training']):,} roofs, with {len(train['validation']):,} separate validation roofs. The second pass learned which additional features to draw on {len(bundle['roster']['train']):,} development roofs and set its acceptance levels on {len(bundle['roster']['validation']):,} separate roofs.",
        "",
        f"The paired evaluation covers {len(rows)} roofs. Both versions used the same footprint and photograph for each roof. Survey evidence for each new test panel opened after the drawings were frozen.",
        "",
        f"On the {len(complete)} new roofs with complete surveys, {sum(whole_roof(r, BEFORE) for r in complete)} → {sum(whole_roof(r, AFTER) for r in complete)} matched every surveyed ridge, hip, valley and summit, matched every face at 50% overlap and produced no extra feature. Among the {len(valley_roofs)} roofs with a surveyed valley, {sum(whole_roof(r, AFTER) for r in valley_roofs)} met that whole-roof standard. The test measures the surveyed geometry at the matching tolerances below.",
        "",
        "## Fold detection",
        "",
        "Each pair reads v31 → v32.1. A typed fold matches once within 0.5 m and 10°, with at least half the length supported in both directions. Length covered also credits partial traces. Unresolved additions in a partial reference have their own column.",
        "",
        "| Reference | Fold | Marked | Missed | Confirmed false | Other unconfirmed | Marked length covered |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, items in panels.items():
        for k in run.model.trial.KINDS:
            a, b = [group(items, v, k) for v in (BEFORE, AFTER)]

            def pair(key, a=a, b=b):
                return counts(a, key) + " → " + counts(b, key)

            doc.append(
                f"| {name} ({len(items)}) | {k.title()} | {a['marked']} | {pair('missed')} | {pair('contradicted')} | {pair('unconfirmed')} | {a['coveredM']:.1f} → {b['coveredM']:.1f} / {a['markedM']:.1f} m |"
            )
    doc.extend(
        [
            "",
            "## Apexes",
            "",
            "Bern has surveyed peak points and a 0.5 m matching radius. The survey marks the highest set of summits. The six Mooroolbark drawings supply ridge–hip junctions as a partial proxy. The Christchurch laser references have no complete summit labels.",
            "",
            "| Reference | Points | Found | Missed | Confirmed false |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, items in panels.items():
        a, b = [group(items, v, "apex") for v in (BEFORE, AFTER)]
        doc.append(
            f"| {name} | {a['marked']} | {a['matched']} → {b['matched']} | {a['missed']} → {b['missed']} | {counts(a, 'contradicted')} → {counts(b, 'contradicted')} |"
        )
    doc.extend(
        [
            "",
            "## Roof faces",
            "",
            "The earlier baseline receives credit for faces implied by its original folds, with a 0.5 m snap to the eave. Swiss reference faces come from contiguous, visible survey planes of at least 2 m². Face matches use one-to-one intersection over union. At 50% overlap the shape can still need a substantial correction. A roof counts as fully matched only when every surveyed face and every predicted face match.",
            "",
            "| Reference | Marked faces | Found at 50% | Found at 75% | Extra faces | Roofs with all faces matched at 50% |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, items in panels.items():
        a, b = [group(items, v, "faces") for v in (BEFORE, AFTER)]
        if not a:
            continue
        doc.append(
            f"| {name} | {a['marked']} | {a['matched']} → {b['matched']} | {counts(a, 'at75')} → {counts(b, 'at75')} | {counts(a, 'extra')} → {counts(b, 'extra')} | {counts(a, 'allAt50')} → {counts(b, 'allAt50')} |"
        )
    doc.extend(
        [
            "",
            "The human face comparison scores only areas bounded by their marks and the roof outline. Five of the six local drawings are partial. Faces and summits are unscored on Christchurch. Photographs and laser heights there are evidence for individual folds.",
            "",
            "## Mooroolbark examples",
            "",
            "![Earlier drawings, the new face model and the independent human marks](mooroolbark-comparison.jpg)",
            "",
            "| Roof | Valleys found | Ridges found | Hips found | Junctions found | Human faces matched |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in panels["Mooroolbark human edits"]:
        uid = r["id"]
        url = "http://127.0.0.1:3008/scenes?" + urlencode(
            dict(
                scene=r["scene"],
                object=uid,
                layer="model",
                valleys="segments",
                frame="all",
                lots="all",
                status="all",
            )
        )
        address = NAMES.get(uid, r["scene"] + " · " + uid[:5])
        metrics = [
            f"{r[BEFORE][k]['matched']} → {r[AFTER][k]['matched']} / {r[AFTER][k]['marked']}"
            for k in ("valley", "ridge", "hip", "apex", "faces")
        ]
        doc.append(f"| [{address}]({url}) | " + " | ".join(metrics) + " |")
    diagnoses = OUT / "candidate-diagnoses.json"
    if diagnoses.is_file():
        audit = run.old.read(diagnoses)
        if audit["seal"] != run.old.digest(run.SEAL):
            raise ValueError("Candidate diagnoses refer to an older set of drawings")
        doc.extend(
            [
                "",
                "## Where the model lost marked lines",
                "",
                "A candidate can have the right geometry and still carry the wrong fold type. Each mark and candidate can match once within a fold type. A skipped candidate had sufficient geometric agreement to be scored by the selector. Competing geometry was already occupied by another line or excluded because of its proximity to an earlier prediction. These comparisons diagnose the misses after testing.",
                "",
                "| Reference | Feature | Drawn | Candidate skipped | Competing geometry | No matching candidate |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for key, diagnoses_by_kind in audit["groups"].items():
            for kind, freq in diagnoses_by_kind.items():
                doc.append(
                    f"| {key} | {kind.title()} | {freq['drawn']} | {freq['candidate skipped']} | {freq['competing geometry']} | {freq['no matching candidate']} |"
                )
        doc.extend(["", "[Every marked line and summit](candidate-diagnoses.csv)"])
        details = saved(OUT / "candidate-diagnoses.json.gz")
        case = [q for q in details if q["roof"] == "37ff5c02f77869d5"]
        gaps = [q for q in case if q["feature"] == "valley" and q["diagnosis"] != "drawn"]
        ridges = [q for q in case if q["feature"] == "ridge"]
        if len(gaps) == 1:
            q = gaps[0]
            doc.extend(
                [
                    "",
                    f"At 29 Cambridge Road, the only unmatched valley mark is {100 * q['lengthM']:.1f} cm, or {q['sourcePixels']:.2f} original pixels. All other signed valleys match. Of {len(ridges)} ridge marks, {sum(t['lengthM'] < 0.5 for t in ridges)} are shorter than the 0.5 m matching tolerance. The longest missed ridge is {max(t['lengthM'] for t in ridges if t['diagnosis'] != 'drawn'):.1f} m. The table retains every original mark.",
                ]
            )
    if (OUT / "valleys-three-versions.json").is_file():
        history = run.old.read(OUT / "valleys-three-versions.json")["panels"]
        doc.extend(
            [
                "",
                "## Valley history on the same roofs",
                "",
                "| Roofs | Model | Marked | Missed | Confirmed false | Unconfirmed | Length covered |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for group_name, keys in (
            ("Six signed Mooroolbark drawings", ["human Mooroolbark"]),
            ("132 confirmation roofs", ["confirmation Bern", "confirmation Christchurch"]),
        ):
            for v in ("v30.1", "v31", "v32.1"):
                metrics = {k: sum(history[key][v][k] for key in keys) for k in history[keys[0]][v]}
                doc.append(
                    f"| {group_name} | {v} | {metrics['marked']} | {metrics['missed']} | {metrics['contradicted']} | {metrics['unconfirmed']} | {metrics['coveredM']:.1f} / {metrics['markedM']:.1f} m |"
                )
        doc.extend(["", "[Per-roof comparison with v30.1](valleys-three-versions.csv)"])
    if (OUT / "wing-crop-results.json").is_file():
        training = run.old.read(OUT / "wing-crop-fit.json")
        experiment = run.old.read(OUT / "wing-crop-results.json")["groups"]["human Mooroolbark"]
        valleys, peaks = experiment["valley"], experiment["apex"]
        doc.extend(
            [
                "",
                "## Overlapping aerial crops",
                "",
                f"The trial viewed each roof at two closer scales and combined proposals that recurred in overlapping windows. It excluded features at artificial crop edges. A second model learned selection on {len(training['roofs']['train'])} separate training roofs and used {len(training['roofs']['validation'])} other roofs to check its thresholds.",
                "",
                f"On the six local drawings, {valleys['candidateCount']} valley proposals included geometry matching {valleys['candidate']} of the {valleys['missed']} missed valley marks. The {peaks['candidateCount']} summit proposals included {peaks['candidate']} of {peaks['missed']} missed marked junctions. No threshold found enough correct additions across separate validation roofs to improve total errors. The scene viewer uses the tested v32.1 selection.",
                "",
                "[Wing-crop fit and validation](wing-crop-fit.json) · [Per-roof trial outcomes](wing-crop-measurements.csv)",
            ]
        )
    if (OUT / "victorian-apex-results.json").is_file():
        vic = run.old.read(OUT / "victorian-survey.json")
        experiment = run.old.read(OUT / "victorian-apex-results.json")
        test = experiment["aerial"]["test"]
        before, after = test["base"], test["learned"]
        doc.extend(
            [
                "",
                "## Independent Victorian summit trial",
                "",
                f"The Wangaratta sample has {sum(s['roofs'] for s in vic['counts'].values())} roofs with usable building returns in two flight strips. Each training mark had to occur in both independently fitted surfaces. Two tiles supplied {vic['counts']['train']['roofs']} training roofs, another supplied {vic['counts']['validation']['roofs']} validation roofs and a fourth supplied {test['roofs']} test roofs. The model input was colour sampled on a 40 cm laser grid. These inputs differ from the original Mooroolbark camera imagery. [Victorian survey source](https://www.land.vic.gov.au/maps-and-spatial/imagery/elevation-data/major-lidar-projects/3d-regional-towns-lidar-2018-19)",
                "",
                f"On the test roofs, both the baseline and the trial detected {before[1]} of {before[0]} corroborated summits. Unmatched summit predictions went from {before[3]} to {after[3]}. The trial stays outside the released model. The validation tile contained {vic['counts']['validation']['valley']} corroborated valleys, and the test tile contained {vic['counts']['test']['valley']}. This sample cannot establish a valley gain.",
                "",
                "[Source and split](victorian-survey.json) · [Per-flight and corroborated marks](victorian-fold-labels.json.gz) · [Summit trial results](victorian-apex-results.json)",
            ]
        )
    doc.extend(
        [
            "",
            "## Evidence and reproduction",
            "",
            "The two sealed releases, source identities, training splits and one-to-one results are recorded beside this report. The reference peak definition and physical coverage of the survey apply to all results. The address batch measures where the model can produce a drawing. A closed partition covers its traced footprint even when it divides it incorrectly.",
            "",
            "With the registered source tiles in place, run `python -m scripts.ml.training.confirm_roof_faces score` to repeat the paired evaluation and `python -m scripts.ml.training.map_mooroolbark_faces --release` for the address batch. The Victorian trial starts with `python -m scripts.ml.training.victorian_roof_folds` and then `python -m scripts.ml.training.validate_victorian_apexes`.",
            "",
            "[First face experiment](../roof-faces-v32/results.json) · [Training and acceptance results](training.json) · [Frozen drawing identities](drawing-seal.json) · [Per-roof scores](verification-by-roof.csv) · [Mapped Mooroolbark addresses](mooroolbark-addresses.csv) · [Swiss source registration](bern.json) · [Christchurch imagery](christchurch.json) · [Independent laser flight](verification-flight.json)",
        ]
    )
    if (OUT / "mooroolbark-batch.json").exists():
        batch = run.old.read(OUT / "mooroolbark-batch.json")
        doc.extend(
            [
                "",
                f"Across {batch['mapped']:,} address-matched Mooroolbark roofs, {batch['multiple']:,} were split into multiple regions. The total is {batch['regions']:,} predicted faces, including {batch['mapped'] - batch['multiple']:,} roofs returned as a single region. {batch['withOpen']:,} contain a fold with an unresolved face connection and {batch['withUntyped']:,} contain a boundary awaiting a fold type. Those two groups can overlap.",
            ]
        )
    (OUT / "README.md").write_text("\n".join(doc) + "\n")
    with (OUT / "verification-by-roof.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "panel",
                "region",
                "roof",
                "feature",
                "version",
                "references",
                "found",
                "missed",
                "confirmed_false",
                "unconfirmed",
                "covered_m",
                "marked_m",
                "fully_matched_faces",
            ]
        )
        for r in rows:
            for v in (BEFORE, AFTER):
                for k in (*run.model.trial.KINDS, "apex", "faces"):
                    s = r[v].get(k)
                    if s:
                        w.writerow(
                            [
                                r["panel"],
                                r["region"],
                                r["id"],
                                k,
                                v,
                                s["marked"],
                                s["matched"],
                                s["missed"],
                                s.get("contradicted", s.get("extra")),
                                s.get("unconfirmed"),
                                s.get("coveredM"),
                                s.get("markedM"),
                                s.get("allAt50"),
                            ]
                        )
    overlay()


if __name__ == "__main__":
    publish()

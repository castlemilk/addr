"""Publish paired valley measurements and a source-aerial comparison of the two gable arms."""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point

from .. import roof_continuous_valleys as model
from ..scene_training import atomic_json
from . import evaluate_continuous_valleys as trial
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_structure import font
from .report_simple_valleys import POT, RIDGE, VALLEY, draw_lines

OUT = trial.OUT
BASE, NEW = trial.old.NEW, trial.NEW
LOCAL = "http://127.0.0.1:3008/scenes?scene=house-30296&object=0ead4a2d63f58042&layer=model&valleys=continuousvalleys&frame=all&lots=all&status=all"


def gallery(row):
    with trial.roster.area(row["panel"]) as key:
        for uid, im, _, g, ref, _, _ in trial.old.first.old.first.references(key, row["tile"]):
            if uid != row["id"]:
                continue

            def layer(version, kind):
                return [
                    q["points"]
                    for q in row[version]["lines"]
                    if q["kind"] == kind
                    and (kind == "valley" or q["id"].startswith("cross-gable-ridge"))
                ]

            xy = np.asarray([*layer(NEW, "valley"), *layer(NEW, "ridge"), *ref["valley"]]).reshape(
                -1, 2
            )
            w, h = 300, 237
            pad = 2.7 / g
            original, origin, scale = crop(im, [*(xy.min(0) - pad), *(xy.max(0) + pad)], (w, h))
            paper = Image.new("RGB", (4 * w + 5 * 14, h + 125), "#f7f6ef")
            pen = ImageDraw.Draw(paper)
            pen.text(
                (14, 9),
                "One straight valley on each side of the smaller gable",
                font=font(23, True),
                fill=POT,
            )
            labels = [
                "Original aerial",
                "v43.1   ·   3 valley strokes",
                "v44   ·   2 valley strokes",
                "Survey   ·   4 marked spans",
            ]
            for i, (x, title) in enumerate(
                zip([14 + k * (w + 14) for k in range(4)], labels, strict=True)
            ):
                img = original.copy()
                if i in (1, 2):
                    v = BASE if i == 1 else NEW
                    draw_lines(
                        img,
                        origin,
                        scale,
                        [q["points"] for q in row[v]["lines"] if q["kind"] == "ridge"],
                        RIDGE,
                    )
                    draw_lines(img, origin, scale, layer(v, "valley"), VALLEY)
                    if i == 1:
                        merged = next(q for q in row[NEW]["lines"] if q.get("faceSpans"))
                        first, second = merged["faceSpans"]
                        ids = {q["id"]: q for q in row[BASE]["lines"]}
                        a, b = [np.array(ids[s["id"]]["points"]) for s in (first, second)]
                        j, k = np.unravel_index(
                            np.linalg.norm(a[:, None] - b, axis=2).argmin(), (2, 2)
                        )
                        joint = ((a[j] + b[k]) / 2 - origin) / scale
                        xj, yj = joint
                        hi = ImageDraw.Draw(img)
                        hi.ellipse((xj - 7, yj - 7, xj + 7, yj + 7), outline="white", width=2)
                elif i == 3:
                    draw_lines(img, origin, scale, ref["ridge"], RIDGE)
                    draw_lines(img, origin, scale, ref["valley"], VALLEY)
                pen.text((x, 46), title, font=font(16, True), fill=POT)
                paper.paste(img, (x, 71))
            y = h + 84
            for x, color, label in [(14, VALLEY, "Valley"), (118, RIDGE, "Ridge")]:
                pen.line((x, y + 8, x + 24, y + 8), fill=POT, width=6)
                pen.line((x, y + 8, x + 24, y + 8), fill=color, width=3)
                pen.text((x + 31, y), label, font=font(14), fill=POT)
            pen.ellipse((223, y + 1, 237, y + 15), fill="#41525a", outline=POT, width=1)
            pen.ellipse((225, y + 3, 235, y + 13), outline="white", width=1)
            pen.text((246, y), "Former split in the upper valley", font=font(14), fill=POT)
            pen.text((paper.width - 216, y), "28141EF5   ·   © swisstopo", font=font(14), fill=POT)
            paper.save(OUT / "28141ef5.jpg", quality=95)
            # Group marks only for this pictured gable. Both model versions see the same four
            # untouched survey spans. Score the best single prediction across each pair.
            by_y = sorted(ref["valley"], key=lambda p: np.asarray(p)[:, 1].mean())
            case = {}
            for name, pair in (("upper", by_y[:2]), ("lower", by_y[2:])):
                marks = (np.asarray(pair) * g).tolist()
                case[name] = {}
                for v in (BASE, NEW):
                    ls = (np.asarray(layer(v, "valley")) * g).tolist()
                    best = max(trial.spans.measure(marks, [q])["coveredM"] for q in ls)
                    union = trial.spans.measure(marks, ls)
                    case[name][v] = dict(
                        bestSingleStrokeM=best,
                        unionCoveredM=union["coveredM"],
                        markedM=union["markedM"],
                    )
            merged = next(q for q in row[NEW]["lines"] if "faceSpans" in q)
            by_id = {s["id"]: s for s in row[BASE]["lines"]}
            parts = [by_id[q["id"]] for q in merged["faceSpans"]]
            first, second = np.array([q["points"] for q in parts])
            i, j = np.unravel_index(
                np.linalg.norm(first[:, None] - second, axis=2).argmin(), (2, 2)
            )
            middle = first[i]
            case["upper"]["oldGapM"] = float(np.linalg.norm(middle - second[j]) * g)
            case["upper"]["oldBendM"] = LineString(merged["points"]).distance(Point(middle)) * g
            case["upper"]["physicalLengthM"] = LineString(merged["points"]).length * g
            atomic_json(OUT / "28141ef5.json", case)
            return case
    raise ValueError("Original image unavailable")


def totals(rows, mode):
    versions = (trial.old.NATIVE, trial.NATIVE) if mode == "aerial" else (BASE, NEW)
    return dict(
        roofs=len(rows),
        joined=sum(r["changes"][mode]["joinedRuns"] for r in rows),
        outlets=sum(len(r["changes"][mode]["outletChanges"]) for r in rows),
        **{
            v: {
                k: round(sum(r[v][k] for r in rows), 4)
                for k in (
                    "marked",
                    "drawn",
                    "missed",
                    "false",
                    "whole",
                    "markedM",
                    "coveredM",
                    "unsupportedM",
                    "unconfirmed",
                    "faceErrors",
                )
            }
            for v in versions
        },
    )


def verify_inference(rows):
    """Run the image-to-graph path without the archived model drawing or survey marks."""
    checks = []
    for r in rows:
        panel, tile = r["panel"], r["tile"]
        with trial.roster.area(panel) as key:
            grid = (
                trial.roster.previous.earlier.tile_surface(tile)
                if panel in trial.roster.SHEETS
                else trial.roster.previous.tile_surface(panel, tile)
            )
            for (
                uid,
                im,
                roof,
                g,
            ) in trial.roster.previous.earlier.last.previous.frames.roster.frames(key, tile):
                if uid != r["id"]:
                    continue
                registered = trial.roster.previous.earlier.surface(grid, uid, roof, g)
                for version, surface in ((trial.NATIVE, None), (trial.NEW, registered)):
                    graph = model.predict(im, roof, g, surface)
                    if trial.compact(graph) != r[version]:
                        raise ValueError("Full image inference differs from the sealed graph")
                    action = graph["valleyContinuity"]
                    checks.append(
                        dict(
                            id=uid,
                            panel=panel,
                            version=version,
                            identical=True,
                            joins=action["joinedRuns"],
                            outlets=len(action["outletChanges"]),
                        )
                    )
                break
    if len(checks) != len(rows) * 2:
        raise ValueError("Missing full image inference case")
    atomic_json(
        OUT / "inference-check.json", dict(checkpoint=model.DIGEST(model.CARD), results=checks)
    )


def report():
    rows = saved(OUT / "scores.json.gz")
    drawings = saved(OUT / "drawings.json.gz")
    controls = json.loads((OUT / "controlled-splits.json").read_bytes())["cases"]
    tests = [r for r in controls if r["status"] == "tested"]
    groups = {
        "Mooroolbark human edits": [r for r in rows if r["panel"] == "human"],
        "Earlier Swiss surveys": [
            r for r in rows if r["panel"] != "human" and r["panel"] not in trial.roster.SHEETS
        ],
        "First new Swiss sheet": [r for r in rows if r["panel"] == trial.roster.FRESH],
        "Final unseen Swiss sheet": [r for r in rows if r["panel"] == trial.roster.FINAL],
    }
    book = {
        mode: {label: totals(rs, mode) for label, rs in groups.items()}
        for mode in ("aerial", "fused")
    }
    atomic_json(OUT / "comparison.json", book)
    target = next(r for r in drawings if r["id"] == trial.old.first.TARGET)
    fresh_rows = [r for r in drawings if r["panel"] == trial.roster.FINAL]
    sentinel = next((r for r in fresh_rows if r["changes"]["fused"]["joinedRuns"]), fresh_rows[0])
    verify_inference((target, sentinel))
    case = gallery(target)
    by_id = {r["id"]: r for r in rows}
    eight = json.loads((trial.old.OUT / "eight-valleys.json").read_bytes())
    kept = sum(e["reference"] in by_id[e["roof"]][NEW]["matches"] for e in eight)
    with (OUT / "per-roof.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "roof",
                "panel",
                "drawing",
                "marked",
                "drawn",
                "misses",
                "false",
                "unconfirmed",
                "full",
                "marked_m",
                "covered_m",
                "unsupported_m",
                "joined_runs",
                "corrected_outlets",
                "face_errors",
            ]
        )
        for r in rows:
            for v in trial.VERSIONS:
                s = r[v]
                mode = "aerial" if v in (trial.old.NATIVE, trial.NATIVE) else "fused"
                change = (
                    r["changes"][mode]
                    if v in (trial.NATIVE, NEW)
                    else {"joinedRuns": 0, "outletChanges": []}
                )
                writer.writerow(
                    [
                        r["id"],
                        r["panel"],
                        v,
                        *[
                            s[k]
                            for k in (
                                "marked",
                                "drawn",
                                "missed",
                                "false",
                                "unconfirmed",
                                "whole",
                                "markedM",
                                "coveredM",
                                "unsupportedM",
                            )
                        ],
                        change["joinedRuns"],
                        len(change["outletChanges"]),
                        s["faceErrors"],
                    ]
                )

    def table(mode):
        before, after = (trial.old.NATIVE, trial.NATIVE) if mode == "aerial" else (BASE, NEW)
        out = [
            "| Reference | Roofs | Marked metres covered | Missed marks | False valley lines | Full mark matches |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, group in book[mode].items():
            a, b = group[before], group[after]
            out.append(
                f"| {label} | {group['roofs']} | {a['coveredM']:.2f} → {b['coveredM']:.2f} of {b['markedM']:.2f} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['whole']} → {b['whole']} |"
            )
        return "\n".join(out)

    target_scores = by_id[target["id"]]
    a, b = target_scores[BASE], target_scores[NEW]
    upper, lower = case["upper"], case["lower"]
    changes = target["changes"]["fused"]
    fresh = book["fused"]["Final unseen Swiss sheet"]
    tested_roofs = len({r["roof"] for r in tests})
    tested = sum(r["assembled"] for r in tests)
    faithful = sum(r["rejoined"] for r in tests)
    blocked = sum(r["stoppedAtRidge"] for r in tests)
    with open(OUT / "README.md", "w") as f:
        f.write(f"""# Continuous straight valleys on pitched roofs

At the small gable of 28141EF5, v44 draws one straight upper valley and one straight lower valley. The old upper valley was split where an internal face changed. The two pieces touched with a {upper["oldGapM"]:.3f} m gap and their intermediate vertex lay {upper["oldBendM"]:.3f} m off the endpoint-to-endpoint line. A ridge and the two valley arms share one physical junction.

![Aerial, earlier strokes, continuous strokes and the four published survey marks](28141ef5.jpg)

| 28141EF5, aerial and measured heights | v43.1 | v44 |
|---|---:|---:|
| Upper valley strokes | 2 | 1 |
| Upper survey coverage by one stroke, of {upper[NEW]["markedM"]:.2f} m | {upper[BASE]["bestSingleStrokeM"]:.2f} m | {upper[NEW]["bestSingleStrokeM"]:.2f} m |
| Lower survey coverage, of {lower[NEW]["markedM"]:.2f} m | {lower[BASE]["unionCoveredM"]:.2f} m | {lower[NEW]["unionCoveredM"]:.2f} m |
| All valley metres covered, of {b["markedM"]:.2f} m | {a["coveredM"]:.2f} | {b["coveredM"]:.2f} |
| Drawn metres outside survey support | {a["unsupportedM"]:.2f} | {b["unsupportedM"]:.2f} |
| Misses under one-to-one mark matching | {a["missed"]} | {b["missed"]} |
| False predictions under one-to-one mark matching | {a["false"]} | {b["false"]} |

The upper line is {upper["physicalLengthM"]:.2f} m from the common junction to the outlet. For the lower line, the projecting gable's two mapped eaves constrain the possible outlets. Both a sustained photo edge and a concave measured height profile support trimming {changes["outletChanges"][0]["changeM"]:.2f} m. The inner portion of the lower arm still falls outside the survey tolerance. The two short marks on each arm include an unmarked gap. All four published marks stay intact for scoring. [Measurements for each arm](28141ef5.json)

## Paired results

Every row compares v43.1 and v44 on identical photographs, footprints and available heights. The first new Swiss sheet was available for the controlled split check. Predictions for the final sheet were sealed before its valley marks were scored. All evaluation IDs are distinct from earlier fitting and calibration roofs. The six Mooroolbark roofs have human line edits. Their false column counts contradicted lines and the CSV also records unresolved lines. [Drawing seal](first-drawing-seal.json) · [Per-roof scores](per-roof.csv)

{table("fused")}

Length uses the union of reference intervals within 0.5 m and 10 degrees of the drawing. The same one-to-one matching used for v43.1 supplies the misses, false positives and full matches. It can penalise one long physical line even when it covers two reference fragments. A drop in the false-line count can also come from consolidating duplicate records. The final sheet naturally triggered {fresh["joined"]} joins and {fresh["outlets"]} outlet corrections. {kept} of the eight previously recovered marks still match. [Survey and imagery manifests](confirmation/source.json) · [Height raster manifests](confirmation/height-sources.json)

### Aerial imagery alone

{table("aerial")}

## Controlled split and junction tests

We introduced one extra face boundary at the midpoint of survey-matched valleys, then added a ridge ending at that same point as a separate control. On {len(tests)} eligible valleys across {tested_roofs} roofs, {tested} returned to a single stroke. {faithful} covered at least 99% of the pre-split drawing within 2.5 cm. The other control preserved the ridge junction in {blocked} cases. Of {len(controls)} matched lines, {len(controls) - len(tests)} could not be split into two valid faces while preserving the other classified geometry or were shorter than 1.5 m. These are constructed tests of continuity. The natural roof scores are in the tables above. [Individual controls](controlled-splits.json)

## Model and display

The v43.1 detector supplies the candidate creases. v44 walks touching valley edges through a shared face, requires straightness along the entire run, and stops at eaves, openings, apexes and classified junctions. Exact geometry keeps its existing face boundaries. Small bends introduced by the face partition are straightened only when both incident faces can still support each section. The exported physical line has two endpoints and retains its original face sections in `faceSpans`. Both scene views render the accepted valley as a solid stroke. The full image-to-drawing pipeline also reproduced the sealed lines, faces and apexes on 28141EF5 and the changed final-sheet roof in both sensor modes. [Full inference check](inference-check.json) · [24 Cambridge Road in Scenes]({LOCAL})
""")
    print(
        "Controls",
        tested,
        faithful,
        blocked,
        "of",
        len(tests),
        "on",
        tested_roofs,
        "roofs; eight",
        kept,
    )
    print(json.dumps(book["fused"]))


if __name__ == "__main__":
    report()

"""Publish matched, missed and falsely added measured branches alongside the image-only trial."""

import base64
import csv
import io
import json
from collections import Counter
from html import escape

import numpy as np
from PIL import Image
from shapely.geometry import box

from . import evaluate_measured_valleys as run
from . import report_missing_valleys as photo
from .prepare_parallel_folds import saved

V = run.V
OUT = run.OUT


def numbers(a, b):
    return f"| {a['fullValleys']} → {b['fullValleys']} | {a['coveredM']:.2f} → {b['coveredM']:.2f} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} |"


def nearby(line, others, g, metres, angle, fraction):
    """Compare offset over the shared interval, including shorter strokes on the same crease."""
    p = np.asarray(line, float) * g
    v = p[1] - p[0]
    length = np.linalg.norm(v)
    if length < 0.01:
        return False
    u = v / length
    for other in others:
        q = np.asarray(other, float) * g
        delta = q[1] - q[0]
        size = np.linalg.norm(delta)
        if size < 0.01 or abs(delta @ u) / size < np.cos(np.deg2rad(angle)):
            continue
        t = (q - p[0]) @ u
        shared = min(length, max(t)) - max(0, min(t))
        if shared < fraction * min(length, size):
            continue
        mid = (min(length, max(t)) + max(0, min(t))) / 2
        point = q[0] + delta * (mid - t[0]) / (t[1] - t[0])
        if np.linalg.norm(point - (p[0] + mid * u)) <= metres:
            return True
    return False


def accepted(marks, pred, g):
    return {pred[j]["id"] for _, j in run.old.run.old.compare("valley", marks, pred, g)}


def error_crop(im, g, points, earlier, marks):
    p = np.asarray(points)
    x, y = p.mean(axis=0)
    side = max(8 / g, np.linalg.norm(p[1] - p[0]) * 1.55)
    crop = box(x - side * 0.70, y - side * 0.50, x + side * 0.70, y + side * 0.50)
    sheet = Image.new("RGB", (250 * 4, 170), "white")
    for k, (lines, colour) in enumerate(
        (([], "white"), (earlier, "#ffc36e"), ([points], "#54ffb7"), (marks, "#ed9bff"))
    ):
        sheet.paste(photo.panel(im, crop, lines, colour, 250, 170), (k * 250, 0))
    file = io.BytesIO()
    sheet.save(file, format="JPEG", quality=90)
    return base64.b64encode(file.getvalue()).decode("ascii")


def error_gallery(errors, images):
    reasons = Counter(q["reason"] for q in errors)
    body = [
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>False valley additions</title>",
        "<style>body{max-width:62.5rem;margin:3rem auto;padding:0 1rem;background:#faf9f4;color:#183d34;font:1rem/1.45 system-ui}h1,h2{line-height:1.2}figure{margin:1.7rem 0 2.6rem}img{width:100%;display:block}figcaption{font-size:.9rem}nav{display:flex;gap:1.2rem;flex-wrap:wrap}a{color:#126454}.labels{display:grid;grid-template-columns:repeat(4,1fr);font-weight:650}</style><main><h1>False valley additions on the untouched Swiss roofs</h1>",
        "<nav>"
        + " ".join(
            f'<a href="#group-{i}">{escape(reason)} ({count})</a>'
            for i, (reason, count) in enumerate(reasons.most_common())
        )
        + "</nav>",
    ]
    for i, (reason, _) in enumerate(reasons.most_common()):
        body.append(f'<section id="group-{i}"><h2>{escape(reason)}</h2>')
        for q in errors:
            if q["reason"] != reason:
                continue
            tag = q["review"].split("#")[-1]
            body.append(
                f'<figure id="{escape(tag)}"><div class="labels"><span>Aerial</span><span>v36.1 valleys</span><span>New stroke</span><span>Survey valleys</span></div><img loading="lazy" src="data:image/jpeg;base64,{images[tag]}" alt="Aligned aerial and three overlays showing the earlier valleys, new stroke and surveyed geometry"><figcaption><a href="#{escape(tag)}">{escape(q["roof"])} · {escape(q["stroke"])}</a> · {escape(q["source"])}</figcaption></figure>'
            )
        body.append("</section>")
    body.append("<footer>Swiss aerials and survey geometry © swisstopo.</footer></main></html>")
    (OUT / "fresh-false-strokes.html").write_text("\n".join(body))


def error_register(graphs):
    area = run.data.AREA
    folder, manifest, _ = run.data.files(area)
    labels = run.old.run.old.prior.data.labels
    spec = json.loads(manifest.read_bytes())["tiles"]
    errors = []
    images = {}
    displaced = 0
    for _, tile in run.data.jobs(area):
        changed = {
            u: r for (a, u), r in graphs.items() if a == area and r["tile"] == tile and r["changes"]
        }
        for uid, im, _, g, shift, tri in labels.crests.registered_roofs(folder, tile, spec[tile]):
            if uid not in changed:
                continue
            r = changed[uid]
            marks = labels.swiss_lines(tri, g, shift)["valley"]
            before = [q for q in r[V[0]]["lines"] if q["kind"] == "valley"]
            after = [q for q in r[V[1]]["lines"] if q["kind"] == "valley"]

            original = accepted(marks, before, g)
            current = accepted(marks, after, g)
            old_ids = {z["id"] for z in before}
            displaced += len(original - current) - len((current & old_ids) - original)
            earlier = [q["points"] for q in before]
            for q in r["changes"]:
                if q["id"] in current:
                    continue
                if run.old.run.old.compare("valley", marks, [q], g):
                    why = "Another stroke already matched the reference"
                elif nearby(q["points"], earlier, g, 1.5, 12, 0.55):
                    why = "Alongside an earlier valley"
                elif nearby(q["points"], marks, g, 1.0, 20, 0.3):
                    why = "Near a surveyed valley, outside match tolerance"
                else:
                    why = "No nearby aligned surveyed valley"
                tag = uid + "-" + q["id"]
                images[tag] = error_crop(im, g, q["points"], earlier, marks)
                errors.append(
                    dict(
                        tile=tile,
                        roof=uid,
                        stroke=q["id"],
                        source=q["evidence"],
                        score=q["score"],
                        reason=why,
                        points=json.dumps(q["points"]),
                        review="fresh-false-strokes.html#" + tag,
                    )
                )
    error_gallery(errors, images)
    with (OUT / "fresh-false-strokes.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["tile", "roof", "stroke", "source", "score", "reason", "points", "review"],
        )
        w.writeheader()
        w.writerows(errors)
    return Counter(q["reason"] for q in errors), displaced


def main():
    comp = json.loads((OUT / "comparison.json").read_bytes())
    metrics = comp["panels"]
    groups = comp["diagnosed"]
    old = json.loads((photo.OUT / "comparison.json").read_bytes())
    cal = json.loads((OUT / "calibration.json").read_bytes())
    best = cal["selected"]
    fit = json.loads((OUT / "fit.json").read_bytes())
    rows = saved(OUT / "scores.json.gz")
    graphs = run.drawings()
    results = {(r["panel"], r["id"]): r for r in rows}
    with (OUT / "diagnosed-outcomes.csv").open() as f:
        out = list(csv.DictReader(f))
    examples = []
    for group, label in (("absent", "had no candidate"), ("skipped", "previously skipped")):
        recovered = [
            o for o in out if o["group"] == group and o["matched"] == "True" and o["stroke"]
        ]
        if recovered:
            pick = max(recovered, key=lambda o: (o["full"] == "True", float(o["metres"])))
            examples.append((results["confirmation", pick["roof"]], label, int(pick["reference"])))
    new = [r for r in rows if r["panel"] == run.data.AREA]

    def new_matches(r):
        return set(r[V[1]]["matches"]) - set(r[V[0]]["matches"])

    top = max(
        new,
        key=lambda r: (
            len(set(r[V[1]]["whole"]) - set(r[V[0]]["whole"])),
            len(new_matches(r)),
            r[V[1]]["coveredM"] - r[V[0]]["coveredM"],
        ),
    )
    ids = new_matches(top)
    examples.append((top, "untouched survey area", min(ids) if ids else None))
    false = [
        r
        for r in rows
        if r["panel"] in (run.data.AREA, "fresh")
        and r[V[1]]["false"] > r[V[0]]["false"]
        and not new_matches(r)
    ]
    if false:
        bad = max(false, key=lambda r: r[V[1]]["false"] - r[V[0]]["false"])
        examples.append((bad, "false addition", None))
    photo.illustrate(
        examples,
        graphs,
        versions=V,
        sources=run.data.files,
        destination=OUT / "before-after.jpg",
        after_label="Measured additions in green",
    )
    with Image.open(OUT / "before-after.jpg") as sheet:
        sheet.crop((0, 0, sheet.width, 252)).save(OUT / "first-example.jpg", quality=94)
    table = [
        "# Drawing missing roof valleys",
        "",
        "The aerial model learned short branches at interior dormers and eaves. The height-assisted model fits planes to a registered surface-height raster and traces where two measured faces slope into the same seam. It also tests earlier aerial proposals against the height profile. It keeps the geometry of all existing folds and apexes.",
        "",
        "| Evaluation against v36.1 | Roofs | Reference valleys | Full lines | Correctly covered metres | Misses | Confirmed false positives |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, area in (
        ("Mooroolbark human edits, aerial fallback", "human"),
        ("Originally diagnosed Swiss roofs", "confirmation"),
        ("First fresh Swiss sheet, replayed for heights", "fresh"),
        ("Further untouched Swiss sheet", run.data.AREA),
    ):
        p = metrics[area]
        a, b = (p[v] for v in V)
        table.append(f"| {label} | {a['roofs']} | {a['marked']} " + numbers(a, b))
    table += [
        "",
        "## The original 129 misses",
        "",
        "| Previous failure | Marked | Matching candidate from height search | Drawn and matched | Drawn full-length |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, key, n in (("No candidate", "absent", 86), ("Skipped", "skipped", 43)):
        q = groups[key]
        table.append(f"| {label} | {n} | {q['has_candidate']} | {q['matched']} | {q['full']} |")
    credited = Counter(
        (q["group"], q["source"]) for q in out if q["matched"] == "True" and q["stroke"]
    )
    table.extend(
        [
            "",
            f"All {credited['absent', 'measured face intersection']} credited recoveries in the no-candidate group were drawn by intersecting measured planes. In the skipped group, {credited['skipped', 'height-checked earlier proposal']} of the recovered branches came from checking an earlier proposal against heights and {credited['skipped', 'measured face intersection']} from a new face intersection.",
        ]
    )
    table += [
        "",
        "[Each branch and the drawn stroke](diagnosed-outcomes.csv) · [Before and after for every roof](per-roof.csv)",
        "",
        "![Examples of actual additions and survey markings](before-after.jpg)",
        "",
        "## Aerial-only comparison",
        "",
        "| Evaluation against v36.1 | Roofs | Marked | Full lines | Correctly covered metres | Misses | Confirmed false positives |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, area in (
        ("Mooroolbark, automatic", "human"),
        ("Mooroolbark, wider review", "human"),
        ("First fresh Swiss sheet, automatic", "fresh"),
        ("First fresh Swiss sheet, wider review", "fresh"),
    ):
        a = old["panels"][area][V[0]]
        b = old["panels"][area]["v37 wider" if "wider" in name else "v37"]
        table.append(f"| {name} | {a['roofs']} | {a['marked']} " + numbers(a, b))
    table += [
        "",
        f"On the six local edits, {metrics['human'][V[0]]['unconfirmed']} baseline strokes, {metrics['human'][V[1]]['unconfirmed']} automatic strokes and {old['panels']['human']['v37 wider']['unconfirmed']} wider-trial strokes have no human verdict. The local examples have no registered surface grid. Greater Melbourne laser point clouds are distributed under licence. [Local aerial trials and address links](../README.md) · [Vicmap Melbourne survey](https://www.land.vic.gov.au/maps-and-spatial/imagery/elevation-data/major-lidar-projects/greater-melbourne-lidar-2017-18)",
        "",
        "## Training and measurement",
        "",
        f"The height verifier learned from {fit['roofs']:,} separate roofs and {fit['options']:,} measured and perturbed line examples. Another {cal['roofs']} roofs set its threshold. On those calibration roofs it recovered {best['hits']} marks, added {best['full']} full lines and {best['false']} false positives. Both the input image and the height grid are tied to the same geographic footprint using its outer bounds. The Swiss height channel uses the 2023 half-metre laser product. The 2021 aerial photographs and stereo-derived roof vectors supply the survey benchmark. Capture differences can affect comparisons. [Laser raster](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster) · [Building vector production method](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta) · [Height tile sources and checksums](height-sources.json)",
        "",
        f"The {metrics[run.data.AREA][V[0]]['roofs']} roofs on the further sheet had never been used for training, calibration or previous model scoring. Roof identities were checked against the preceding experiments. Paired predictions were frozen before scoring. A matched valley must be within 0.5 m, agree in direction within 10°, and cover at least half the length in both directions. A full valley requires 90% in both directions in one stroke. Length measures the union of supported stretches. [Frozen predictions](drawing-seal.json) · [Results](comparison.json) · [Calibration](calibration.json)",
        "",
    ]
    causes, displaced = error_register(graphs)
    expected = metrics[run.data.AREA][V[1]]["false"] - metrics[run.data.AREA][V[0]]["false"]
    if sum(causes.values()) + displaced != expected:
        raise ValueError("Audit of additional false strokes differs from the benchmark")
    table.extend(
        [
            "## False additions on the untouched sheet",
            "",
            "| Additional unmatched stroke | Count |",
            "|---|---:|",
            *[f"| {key} | {val} |" for key, val in causes.most_common()],
            "",
            f"Reassigning matches across all strokes added {displaced} to the baseline false-positive count. The proximity descriptions use the drawn geometry as a review aid. [Review every false addition on its aerial](fresh-false-strokes.html) · [Coordinates and individual review links](fresh-false-strokes.csv)",
            "",
        ]
    )
    table.extend(
        [
            "## Using registered surface data",
            "",
            "The optional new-branches view reads a surface grid when the scene has one. The grid in `roof-surface.npy` stores elevations in metres with rows southward. Its sibling `roof-surface.json` binds the original aerial with `imageSha256`, the grid bytes with `heightSha256`, and records `source`, `cellMetres` and `originImagePx` (aerial pixel coordinates at the first height sample centre). The local aerial-only fallback is used where a scene has no grid or the roof lacks coverage. The viewer retains human edits as a separate layer.",
            "",
        ]
    )
    if (OUT / "verification.md").is_file():
        table.extend(["[Viewer and engineering checks](verification.md)", ""])
    (OUT / "README.md").write_text("\n".join(table))
    (OUT / "examples.json").write_text(
        json.dumps(
            [
                dict(panel=r["panel"], roof=r["id"], label=label, reference=i)
                for r, label, i in examples
            ],
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

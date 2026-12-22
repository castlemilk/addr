"""Render the automatic predictions and independent references from the sealed roof trial."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import evaluate_roof_structure as study

OUT = study.OUT
WIDTH = 312
HEIGHT = 183


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/" + name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def panel(im, xy, g, labels, kind, lines, points):
    extent = np.asarray(xy).reshape(-1, 2)
    middle = (extent.min(0) + extent.max(0)) / 2
    span = np.ptp(extent, axis=0) + 4 / g
    scale = min(WIDTH / span[0], HEIGHT / span[1], 10)
    origin = middle - np.array([WIDTH, HEIGHT]) / (2 * scale)
    image = im.transform(
        (WIDTH, HEIGHT),
        Image.Transform.AFFINE,
        (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
        resample=Image.Resampling.BILINEAR,
    )
    d = ImageDraw.Draw(image)

    def px(p):
        return tuple((np.asarray(p) - origin) * scale)

    if kind == "valley":
        for line in lines:
            if line["kind"] == "valley":
                a, b = map(px, line["points"])
                d.line([a, b], fill="#002e31", width=5)
                d.line([a, b], fill="#48ebec", width=2)
        for seg in labels:
            a, b = map(px, seg)
            d.line([a, b], fill="#322405", width=5)
            d.line([a, b], fill="#ffd246", width=2)
    else:
        for line in lines:
            if line["kind"] in ("hip", "ridge"):
                d.line(list(map(px, line["points"])), fill="#55d9d1", width=1)
        for pt in labels:
            x, y = px(pt)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ffd246", outline="#362800", width=1)
        for r in points:
            x, y = px(r["point"])
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#45f1e5", outline="#002d33", width=1)
    return image


def sheet(title, rows, kind, path):
    h = 250
    result = Image.new("RGB", (3 * WIDTH + 44, len(rows) * h + 72), "#f6f5ef")
    d = ImageDraw.Draw(result)
    d.text((14, 10), title, fill="#153e36", font=font(24, True))
    header = ("Independent reference", "v30.1 automatic", "v31 automatic")
    for j, label in enumerate(header):
        d.text((14 + j * (WIDTH + 8), 47), label, font=font(16, True), fill="#1f362f")
    for i, (name, im, xy, g, refs, r, caption) in enumerate(rows):
        y = 74 + i * h
        d.text((14, y), name, font=font(16, True), fill="#173c32")
        for j, version in enumerate((None, *study.VERSIONS)):
            layer = r["versions"][version]["automatic"] if version else {"lines": [], "apexes": []}
            img = panel(im, xy, g, [] if version else refs, kind, layer["lines"], layer["apexes"])
            result.paste(img, (14 + j * (WIDTH + 8), y + 24))
        d.text((14, y + 213), caption, font=font(14), fill="#25473f")
    result.save(path, quality=94)


def panels():
    score = study.read(OUT / "results.json")
    by_roof = defaultdict(list)
    for r in score["targets"]:
        by_roof[r["roof"]].append(r)
    selected = defaultdict(list)
    for key, im, _, g, refs, _ in study.historical_rows():
        marks = by_roof[key[-1]]
        subset = [refs[r["mark"] - 1] for r in marks]
        ref = np.asarray(subset).reshape(-1, 2)
        draw = study.drawings()[key]
        matched = [sum(m[v]["matched"] for m in marks) for v in study.VERSIONS]
        name = key[-1] if key[1] == "Christchurch" else key[-1][3:11]
        caption = f"{len(subset)} targeted valley{'s' if len(subset) > 1 else ''}  |  Matched in the automatic drawing   {matched[0]} → {matched[1]}"
        selected[key[1]].append((name, im, ref, g, subset, draw, caption))
    for city, rows in selected.items():
        sheet(
            city + " • targeted valleys",
            sorted(rows, key=lambda row: row[0]),
            "valley",
            OUT / (city.lower() + "-valleys.jpg"),
        )
    records = study.saved(OUT / "per-roof.json.gz")
    swiss = [
        r
        for r in records
        if r.get("apex") and r["region"] == "Bern" and r["apex"]["v31"]["marked"] >= 1
    ]
    swiss.sort(key=lambda r: r["id"])

    # Show examples of improved placement, missed summits and surplus predictions.
    # Selection is for illustration; every roof enters the aggregate metrics.
    def change(r):
        a, b = (r["apex"][v] for v in study.VERSIONS)
        if a["matched"] != b["matched"]:
            return 0.0
        return sum(a["errorsM"]) - sum(b["errorsM"])

    chosen = {
        r["id"]: r
        for r in (
            max(swiss, key=change),
            max(swiss, key=lambda r: r["apex"]["v31"]["missed"]),
            max(swiss, key=lambda r: r["apex"]["v31"]["false"]),
        )
    }
    examples = []
    for tile in sorted({r["tile"] for r in chosen.values()}):
        for uid, im, roof, g, refs in study.panel.swiss_cases(tile, labels=True):
            if uid not in chosen:
                continue
            row = chosen[uid]
            a, b = (row["apex"][v] for v in study.VERSIONS)
            cap = f"{a['marked']} surveyed peaks  |  Within 0.5 m   {a['matched']} → {b['matched']}     Extra points   {a['false']} → {b['false']}"
            examples.append(
                (
                    f"Bern  {uid[3:11]}",
                    im,
                    np.array(roof.exterior.coords),
                    g,
                    refs["apex"],
                    study.drawings()["fresh", "Bern", uid],
                    cap,
                )
            )
    sheet("Apex placement on fresh Bern roofs", examples, "apex", OUT / "apexes.jpg")


def write_report():
    result = study.read(OUT / "results.json")
    panels = result["panels"]
    before, after = study.VERSIONS
    lines = [
        "# Automatic valleys and apexes",
        "",
        "The v31 model draws accepted branches directly on the aerial. The comparison uses v30.1 and v31 automatic drawings from the same photos. Both were frozen before the new survey references were opened.",
        "",
        "## Valley measurements",
        "",
        "| Roof set | Roofs | Marked valleys | Missed, v30.1 → v31 | Confirmed false | Marked length covered | Additional unverified lines |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in panels.items():
        a, b = (data["valleys"][v] for v in study.VERSIONS)
        lines.append(
            f"| {name} | {data['roofs']} | {a['marked']} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['coverageM']:.2f} → {b['coverageM']:.2f} / {a['referenceM']:.2f} m | {a['unresolved']} → {b['unresolved']} |"
        )
    lines += [
        "",
        "Each reference can match one prediction. The existing benchmark uses a 0.50 m positional tolerance, a 10° angular tolerance and at least half of each finite segment in agreement. Length measures how much of the reference is covered and can give partial credit to a line that misses a branch match. Confirmed false lines and lines the available reference cannot verify are counted separately. The Christchurch references cover laser-verifiable folds. Five of the six local drawings have partial human checks.",
        "",
        "## The twelve targeted valleys",
        "",
        "| City | Roof | Mark | Matching photo candidate | Automatic match, v30.1 → v31 | Length covered |",
        "|---|---|---:|---|---:|---:|",
    ]
    for r in sorted(
        result["targets"], key=lambda z: (z["region"] != "Christchurch", z["roof"], z["mark"])
    ):
        a, b = r[before], r[after]
        lines.append(
            f"| {r['region']} | {r['roof']} | {r['mark']} | {'Yes' if r['candidate'] else 'No'} | {int(a['matched'])} → {int(b['matched'])} | {a['coveredM']:.2f} → {b['coveredM']:.2f} / {r['referenceM']:.2f} m |"
        )
    lines += [
        "",
        "[Four Christchurch valleys on the source aerials](christchurch-valleys.jpg) · [Eight Bern valleys on the source aerials](bern-valleys.jpg)",
        "",
        "The new Bern match is on 9C912BEF. Its second arm and the six marks on the other three buildings remain missed. On 15EABE90 one existing line covers parts of two short steps. Complete branch agreement requires separate, correctly placed segments. On the Mooroolbark shared aerial, building 19e7744e lost its 4.13 m match when the realignment moved one endpoint by 0.24 m. The line still covers 3.89 m.",
        "",
        "## Apex measurements",
        "",
        "Peaks are scored as individual points with one-to-one matching within 0.50 m. A model point counts as connected when it is within 0.25 m of a predicted ridge or hip endpoint. The Swiss reference derives peaks from the elevations of connected roof faces.",
        "",
        "| Roof set | Reference points | Matches, v30.1 → v31 | Missed | Extra predictions | Median error among matches | Predicted points meeting a crest |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in (("Fresh Bern", "apex"), ("Mooroolbark human edits", "junctionProxy")):
        a, b = (panels[name][key][v] for v in study.VERSIONS)
        extra = f"{a['false']} → {b['false']}" if a["false"] is not None else "Unscored"
        lines.append(
            f"| {name} | {a['marked']} | {a['matched']} → {b['matched']} | {a['missed']} → {b['missed']} | {extra} | {a['medianM']:.3f} → {b['medianM']:.3f} m | {a['attached']} / {a['drawn']} → {b['attached']} / {b['drawn']} |"
        )
    lines += [
        "",
        "Mooroolbark has signed two-dimensional fold lines. The local point check uses shared endpoints of a non-collinear human-drawn hip and ridge. Those endpoints are a partial proxy for peaks. Christchurch laser transects verify individual folds and do not supply a complete peak inventory.",
        "",
        "[Surveyed and predicted peaks side by side](apexes.jpg) · [See two automatically drawn apexes at 24 Cambridge Road](http://127.0.0.1:3008/scenes?scene=house-30296&object=0ead4a2d63f58042&layer=model&valleys=structure&frame=all&lots=all&status=all)",
        "",
        "## Training and release",
        "",
        "The photo model was fitted on 2,268 other buildings, including 1,534 in Bern and 734 in Christchurch. A further 602 buildings set the operating thresholds. Only Swiss buildings supplied summit labels. The new confirmation panel contains 171 previously unused Swiss buildings on three tiles and 72 Christchurch buildings on 39 tiles. The model, building IDs, original inputs and paired drawings are bound by checksums. Human edits and known diagnostic roofs were excluded from weight fitting and threshold calibration.",
        "",
        "Valley proposals include small endpoint corrections, short bends and links between adjoining folds. The decoder promotes verified image-based replacements and at most one new review branch per roof, checks overlaps in both directions, and preserves existing attachments. Calibration retained an additional alignment when a second image measurement corroborates the change between roof faces. It disabled automatic gap bridging at the tested thresholds. The summit model ranks original image peaks, ridge and hip tips, and junctions. The position check favours an actual crest tip when image support is comparable.",
        "",
        "v31 is available in Scenes as **Automatic valleys and apexes (v31)**. Select **Photographed valley seams (v30.1)** for the baseline. Both operate on the same original aerial. The local regression and the seven Bern misses warrant keeping the current default.",
        "",
        "[Registered training roofs](training.json) · [Calibration](calibration.json) · [Frozen drawing identities](drawing-seal.json) · [Per-roof scores](per-roof.json.gz) · [Results and target-by-target measurements](results.json)",
        "",
        "Imagery and survey sources include swisstopo SWISSIMAGE and swissBUILDINGS3D, plus the registered Christchurch aerial and verification laser flight. [Swiss source assets](bern.json) · [Christchurch roof reservation](christchurch.json) · [Verification flight](verification-flight.json)",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    import onnxruntime

    # The native telemetry worker can outlive its mutex on macOS at interpreter exit.
    onnxruntime.disable_telemetry_events()
    panels()
    write_report()

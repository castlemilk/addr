"""Show the actual crossbar correction and the unchanged ridge junction on the original aerial."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import ridge_crossings as model
from ..valley_trace_examples import font
from .fit_ridge_crossings import REPORT
from .prepare_direct_valleys import digest


def read(path):
    return json.loads(Path(path).read_bytes())


def render():
    case = read(REPORT / "cambridge.json")
    path = REPORT.parent / "cambridge-hips/original.png"
    assert digest(path) == case["photo"]
    a = case["before"]["reviewCrests"]["lines"]
    b = case["after"]["reviewCrests"]["lines"]
    removed = {row["line"] for row in case["after"]["reviewCrests"].get("crossingChecks", [])}
    branch = next(r for r in a if r["id"] == "wing-ridge-3")
    bar = next(r for r in a if r["id"] == "wing-ridge-2")
    span = np.array([*branch["points"], *bar["points"]])
    centre = (span.min(0) + span.max(0)) / 2
    size = 76
    tile = 304
    pad = 18
    gap = 12
    corner = np.floor(centre - size / 2).astype(int)
    with Image.open(path) as f:
        chip = (
            f.convert("RGB")
            .crop((*corner, *(corner + size)))
            .resize((tile, tile), Image.Resampling.BILINEAR)
        )
    plate = Image.new("RGB", (2 * pad + 3 * tile + 2 * gap, tile + 111), "#14211f")
    ink = ImageDraw.Draw(plate)
    ink.text((pad, 10), "27 Cambridge Road", font=font(25, True), fill="#f3f7f5")
    for n, (name, lines) in enumerate((("Original aerial", []), ("V12", a), ("V12.1", b))):
        img = chip.copy()
        d = ImageDraw.Draw(img)
        for r in sorted(
            (r for r in lines if r["kind"] == "ridge"), key=lambda r: r["id"] in removed
        ):
            p = [tuple((np.array(q) - corner + 0.5) * tile / size - 0.5) for q in r["points"]]
            d.line(p, fill="#163435", width=5)
            d.line(p, fill="#ffac7a" if r["id"] in removed else "#6bf3d0", width=3)
        x = pad + n * (gap + tile)
        ink.text((x, 49), name, font=font(17, True), fill="#e1ede8")
        plate.paste(img, (x, 77))
    y = plate.height - 17
    for x, col, label in (
        (pad, "#6bf3d0", "Retained ridge"),
        (pad + 176, "#ffac7a", "Reported crossbar"),
    ):
        ink.line((x, y, x + 25, y), fill=col, width=4)
        ink.text((x + 33, y - 10), label, font=font(15), fill="#d5e3dc")
    plate.save(REPORT / "cambridge-crossbar.jpg", quality=94, subsampling=0)


def summary():
    cam = read(REPORT / "cambridge.json")
    signed, reg, add = (
        read(REPORT / (k + ".json")) for k in ("signed", "regression", "additional")
    )
    junctions = read(REPORT / "surveyed-junctions.json")
    card = read(model.REGISTRATION)
    if any(
        v["registration"] != digest(model.REGISTRATION) for v in (cam, signed, reg, add, junctions)
    ):
        raise ValueError("Mixed crossing checkpoints")
    archive = cam["metrics"]["review"]
    live = cam["savedScene"]["metrics"]["review"]

    def change(row, key, n=0):
        return f"{row['before'][key]:,.{n}f} → {row['after'][key]:,.{n}f}"

    before = cam["before"]["reviewCrests"]["lines"]
    issue = next(r for r in before if r["id"] == "wing-ridge-2")
    length = np.linalg.norm(np.diff(issue["points"], axis=0)) * cam["gsd"]
    j = card["validation"]
    v = dict(zip(j["fields"], j["counts"][j["chosen"]], strict=True))
    text = [
        "# A false crossbar at 27 Cambridge Road",
        "",
        f"The short {length:.2f} m orange ridge crosses the middle of the side-wing ridge. The wing detector generated it from the roof shape and gave it a score of {issue['score']:.3f}. In the original pixels the line has weak evidence on both sides of the crossing. Both ends stop inside the roof. The retained side wing reaches the eave at one end and joins the main ridge at the other.",
        "",
        "![Original pixels next to the earlier and corrected ridge drawings](cambridge-crossbar.jpg)",
        "",
        f"On the archived crop, interior ridge crossings fell from {archive['before']['interiorCrossings']} to {archive['after']['interiorCrossings']}. Coverage of the {archive['before']['markedM']:.2f} m of archived ridge marks was {change(archive, 'coveredM', 2)} m. The archive is partial. Unmatched suggestions with insufficient evidence to classify them fell from {archive['before']['unconfirmed']} to {archive['after']['unconfirmed']}. [Archived drawing and measurements](cambridge.json)",
        "",
        f"The saved scene uses a different roof outline. There the reported crossbar was already absent, and coverage of the same marks was {change(live, 'coveredM', 2)} m. A separate crossing on the right wing stays marked with an amber ring in the comparison panel. Both lines reach the eaves at both ends. [Open the saved Cambridge review](http://127.0.0.1:3008/scenes?scene=house-30286&object=37ff5c02f77869d5&layer=model&valleys=continuity&crestReview=1&frame=all&lots=all&status=all)",
        "",
        "The new decision applies only to near-perpendicular ridge lines that cross well inside both segments. It examines the original aerial on each side of the crossing. A supported arm, an eave attachment, two connected ends, a detected apex at the crossing, or insufficient support for the alternative can preserve a candidate. An ordinary T meeting never enters this comparison. Other fold types and surviving coordinates are preserved.",
        "",
        "## Comparison on separate roofs",
        "",
        "The table covers ridge predictions in the review layer. The crossing count measures where two lines pass through one another. A suggested ridge counts as a false positive if it has no match in a complete Swiss survey. Partial drawings and laser-backed cases require contrary evidence.",
        "",
        "| Set | Interior crossings | Missed ridges | Confirmed false positives | Marked length covered, m |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, q in (
        ("6 signed Mooroolbark edits", signed),
        (f"{reg['roofs']:,} earlier test roofs", reg),
        (f"{add['roofs']:,} additional test roofs", add),
    ):
        r = q["totals"]["review"]
        text.append(
            f"| {n} | {change(r, 'interiorCrossings')} | {change(r, 'missed')} | {change(r, 'wrong')} | {change(r, 'coveredM', 1)} |"
        )
    ctrl = add["controls"]
    ex = card["training"]["examples"]
    held_out = [q["totals"]["review"] for q in (reg, add)]
    removed = sum(r["before"]["drawn"] - r["after"]["drawn"] for r in held_out)
    confirmed = sum(r["before"]["wrong"] - r["after"]["wrong"] for r in held_out)

    def junction_total(key):
        return sum(junctions[split].get(key, 0) for split in ("regression", "additional"))

    text += [
        "",
        f"Across the {reg['roofs'] + add['roofs']:,} held-out roofs the model removed {removed} suggestions. Reference evidence confirms {confirmed} were false positives. The other {removed - confirmed} had insufficient evidence to classify them. The six signed Mooroolbark edits had the same coverage and error counts under both versions. Five of those edits cover only part of the roof drawing.",
        "",
        f"A separate preservation check supplied the model with known junctions from the held-out Swiss surveys. The crossing check retained every marked segment at {junction_total('preservedRightAngleJunctions')} of {junction_total('rightAngleJunctions')} near-right-angle junctions, including {junction_total('preservedTs')} of {junction_total('tJunctions')} three-arm T junctions. This measures whether the filter preserves a known junction when it receives one. [Surveyed junctions](surveyed-junctions.json)",
        "",
        f"Only the {card['training']['roofs']:,} Swiss training roofs fitted the crossing weights. The fit used {ex['observed']} directed examples from actual model crossings, {ex['inserted']:,} inserted proposals and {ex['surveyed']:,} surveyed ridge examples. The Cambridge screenshot served as a development check. Policy selection used {j['roofs']:,} separate roofs. The selected policy removed {v['insertedRemoved']:,.0f} of {v['inserted']:,.0f} deliberately inserted false crossbars and retained {v['surveyControls'] - v['surveyControlRemoved']:,.0f} of {v['surveyControls']:,.0f} surveyed control lines. Of {v['partialControls']:,.0f} inserted lines that partly followed a marked fold, it removed {v['partialRemoved']:,.0f}.",
        "",
        f"On the additional Swiss test roofs, the same intervention removed {ctrl.get('falseRemoved', 0)} of {ctrl.get('falseInserted', 0)} deliberately inserted false bars and removed {ctrl.get('surveyedRemoved', 0)} of {ctrl.get('surveyed', 0)} surveyed control lines. These controlled insertions quantify the targeted behaviour. End-to-end results above include all roofs, including those which produced no crossing. [Signed edits](signed.json) · [Earlier test](regression.json) · [Additional test](additional.json) · [Registered model and validation](../../../scripts/ml/data/fold-model/direct-roof-crossings-v12-1.json)",
    ]
    (REPORT / "README.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    render()
    summary()

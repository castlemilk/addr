"""Write the human-edit and held-out comparisons with aligned crops of the original imagery."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw

from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import evaluate_valley_edge_routes as study
from .prepare_parallel_folds import saved
from .report_roof_faces import NAMES
from .report_roof_structure import font
from .report_valley_endpoint_drawing import panel, url

V = study.V
OUT = study.OUT


def changes(r, versions=V):
    a, b = (r[v] for v in versions)
    return (
        len(b["whole"]) - len(a["whole"]),
        a["missed"] - b["missed"],
        b["coveredM"] - a["coveredM"],
        b["false"] - a["false"],
    )


def source(r, sources=study.data.roster.files):
    if r["panel"] == "human":
        uid, im, roof, g, refs = next(
            t
            for t in study.prior.run.human.references(("human", "Mooroolbark", ""))
            if t[0] == r["id"]
        )
        return im, roof, refs["valley"], NAMES[uid]
    data_dir, manifest, shapes = sources(r["panel"])
    labels = study.prior.run.old.prior.data.labels
    uid, im, roof, g, shift, tri = next(
        t
        for t in labels.crests.registered_roofs(
            data_dir, r["tile"], study.prior.earlier.read(manifest)["tiles"][r["tile"]]
        )
        if t[0] == r["id"]
    )
    return (
        im,
        roof,
        labels.swiss_lines(tri, g, shift)["valley"],
        f"Swiss survey {r['tile']} · {uid}",
    )


def graphic(
    rows, graphs, versions=V, sources=study.data.roster.files, destination=OUT / "before-after.jpg"
):
    w, h = 240, 167
    sheet = Image.new("RGB", (w * 4 + 28, (h + 66) * len(rows) + 35), "#f7f7f2")
    pen = ImageDraw.Draw(sheet)
    for j, label in enumerate(("Original aerial", *versions, "Reference valleys")):
        pen.text((9 + j * (w + 3), 7), label, font=font(16, True), fill="#193e35")
    for i, r in enumerate(rows):
        y = 35 + i * (h + 66)
        im, roof, truth, name = source(r, sources)
        pen.text((9, y), name, font=font(16, True), fill="#193e35")
        graph = graphs[r["panel"], r["id"]]
        lines = [
            [q["points"] for q in graph[v]["lines"] if q["kind"] == "valley"] for v in versions
        ]
        for j, (geom, col) in enumerate(
            zip([[], *lines, truth], [None, "#ffbd6d", "#4df6c4", "#e3a7ff"], strict=True)
        ):
            sheet.paste(panel(im, roof, geom, col, w, h), (8 + j * (w + 3), y + 23))
        a, b = (r[v] for v in versions)
        caption = (
            f"{len(a['whole'])} → {len(b['whole'])} full    {a['coveredM']:.1f} → {b['coveredM']:.1f} m covered"
            f"    {a['missed']} → {b['missed']} missed    {a['false']} → {b['false']} confirmed false"
        )
        pen.text((9, y + h + 29), caption, font=font(14), fill="#285347")
    sheet.save(destination, quality=94)


def row_md(name, panel, versions=V):
    a, b = [panel[v] for v in versions]

    def number(k):
        return f"{a[k]:,} → {b[k]:,}"

    return (
        f"| {name} | {a['roofs']:,} | {a['marked']:,} | {number('fullValleys')} | "
        f"{a['coveredM']:,.2f} → {b['coveredM']:,.2f} / {a['markedM']:,.2f} | "
        f"{number('missed')} | {number('false')} | {number('bothEnds')} |"
    )


def main():
    rows = saved(OUT / "scores.json.gz")
    graphs = study.drawings()
    result = study.prior.earlier.read(OUT / "comparison.json")
    panels = result["panels"]
    train = study.prior.earlier.read(OUT / "training.json")
    local = sorted((r for r in rows if r["panel"] == "human"), key=lambda r: NAMES[r["id"]])
    fresh = [r for r in rows if r["panel"] != "human"]
    scenes = {o["id"]: scene["id"] for _, scene, o, *_ in human_cases(Path("data"))}
    with (OUT / "mooroolbark-edits.csv").open("w") as out:
        wr = csv.writer(out)
        wr.writerow(
            (
                "address or source roof",
                "viewer",
                "version",
                "marked",
                "full",
                "covered_m",
                "marked_m",
                "missed",
                "confirmed_false",
                "unconfirmed",
                "within_half_m_both_ends",
            )
        )
        for r in local:
            for v, mode in zip(V, ("valleyguard", "valleyedges"), strict=True):
                q = r[v]
                wr.writerow(
                    (
                        NAMES[r["id"]],
                        url(scenes[r["id"]], r["id"], mode),
                        v,
                        q["marked"],
                        len(q["whole"]),
                        q["coveredM"],
                        q["markedM"],
                        q["missed"],
                        q["false"],
                        q["unconfirmed"],
                        len(q["precise"]),
                    )
                )
    changed_local = [r for r in local if r["changes"]]
    example = (
        max(changed_local, key=lambda r: changes(r)[:3])
        if changed_local
        else next(r for r in local if r["id"] == "37ff5c02f77869d5")
    )
    better = max(fresh, key=lambda r: (*changes(r)[:3], len(r[V[1]]["whole"]), r[V[1]]["coveredM"]))
    excess = max(
        (r for r in fresh if r["id"] != better["id"]),
        key=lambda r: (changes(r)[3], -changes(r)[1], -changes(r)[2], r[V[1]]["missed"]),
    )
    graphic([example, better, excess], graphs)
    atomic_json(
        OUT / "examples.json",
        dict(
            local=dict(
                id=example["id"],
                address=NAMES[example["id"]],
                viewer=url(scenes[example["id"]], example["id"], "valleyedges"),
            ),
            freshExample=better["id"],
            freshDifficulty=excess["id"],
        ),
    )
    audit = train["crossFittedCandidates"]
    local_panel, fresh_panel = panels["Mooroolbark"], panels["fresh"]
    ci = result["tilePaired95"]
    replay_note = []
    if (OUT / "training-replay.json").exists():
        replay = study.prior.earlier.read(OUT / "training-replay.json")
        if replay["checkpoint"] != study.model.digest(study.model.CARD):
            raise ValueError("Training replay belongs to another checkpoint")
        a, b = [replay["totals"][v] for v in V]
        replay_note = [
            f"On a separate replay of the fitted model over the same 1,191 training marks, automatic matches went from {int(a['matched'])} to {int(b['matched'])} and full lines from {int(a['full'])} to {int(b['full'])}. Covered length went from {a['coveredM']:,.2f} to {b['coveredM']:,.2f} m. These figures describe the fitted examples. [Training replay](training-replay.json)",
            "",
        ]
    report = [
        "# Valley endpoints at roof edges and junctions",
        "",
        "v36 predicts both ends of each possible valley from the original aerial and footprint. A separate visual model checks the seam, the roof planes on both sides, and the image beyond each end. The drawing also checks nearby eaves, ridges and junctions before accepting a new stroke. The scene viewer exposes v36 as a trial. Each pair below reads v35.1 → v36.",
        "",
        "| Paired comparison | Roofs | Marked valleys | Full strokes | Covered / marked length (m) | Misses | Confirmed false | Both ends within 0.5 m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[
            row_md(name, panels[key])
            for name, key in (
                ("Mooroolbark human edits", "Mooroolbark"),
                ("Fresh northeast Swiss survey", "northeast"),
                ("Fresh southeast Swiss survey", "southeast"),
                ("Fresh surveys combined", "fresh"),
            )
        ],
        "",
        f"On the six Mooroolbark roofs, incompletely marked edits leave {local_panel[V[0]]['unconfirmed']} → {local_panel[V[1]]['unconfirmed']} additional strokes unconfirmed. Each full stroke covers at least 90% of the reference and of the prediction, in one continuous line. The one-to-one match uses a 0.5 m tolerance, at most 10° of direction difference and at least half the length on both sides. Covered length counts the union of supported stretches. Both endpoints within 0.5 m is a separate, stricter endpoint check.",
        "",
        f"Across both fresh sheets, resampling paired aerial tiles within each sheet gives a 95% interval of {ci['coveredM'][0]:+.1f} to {ci['coveredM'][1]:+.1f} m for the covered-length change, {ci['fullValleys'][0]:+.0f} to {ci['fullValleys'][1]:+.0f} for full lines, {ci['missed'][0]:+.0f} to {ci['missed'][1]:+.0f} for misses and {ci['false'][0]:+.0f} to {ci['false'][1]:+.0f} for false positives.",
        "",
        "![Original photographs, paired drawings and reference valleys](before-after.jpg)",
        "",
        "## What happened to the 1,191 training gaps",
        "",
        "All 1,191 were verified against their original survey coordinates across 577 roofs. The endpoint network trained on 1,819 measured valleys across 1,475 Swiss roofs, including the 1,191 difficult examples. Of those difficult examples, 694 have one end at the eave, 134 have two, and 363 have both ends inside the outline. A separate 290 roofs in two other tiles supplied the selection thresholds.",
        "",
        f"When the endpoint network was fitted on the other geographic fold, the new search generated at least one matching candidate for {audit['matched']} of the 1,191 previously missing routes, including {audit['full']} with full-length candidates. That leaves {1191 - audit['matched']} with no matching candidate. These are training-set search diagnostics. The table measures lines the model drew automatically after the weights and settings were fixed.",
        "",
        *replay_note,
        "The earlier search estimate of 498 used an encoder previously fitted on these training tiles. The 344-route figure uses fresh random weights for each geographic fold. For the final trial, the endpoint network starts from the v8 encoder and learns from all five training tiles. The independent cross-section network trained from random weights on 114,019 crops from those same training roofs, including true valleys, ridges, hips and incorrect endings.",
        "",
        f"On the fresh sheets, {fresh_panel['missedWithCandidate']} of the {fresh_panel[V[1]]['missed']} remaining misses had a matching candidate. The search supplied no matching candidate for the other {fresh_panel[V[1]]['missed'] - fresh_panel['missedWithCandidate']}. On the Mooroolbark edits the corresponding counts were {local_panel['missedWithCandidate']} with a candidate and {local_panel[V[1]]['missed'] - local_panel['missedWithCandidate']} without.",
        "",
        "## Reproducibility",
        "",
        "The two Swiss sheets were reserved by building identifier and footprint before scoring. Each completed drawing was sealed with its original image, footprint, ground scale and checkpoint identity before reading interior survey lines. The local v35.1 drawings and all six baseline measurements reproduced the previous archive. Evaluation checked ridge, hip and apex coordinates for every paired roof. Swiss aerials and survey geometry are © swisstopo.",
        "",
        "[Human edits and viewer links](mooroolbark-edits.csv) · [All roof scores](per-roof.csv) · [Comparison and intervals](comparison.json) · [Training and calibration](training.json) · [Drawing seal](drawing-seal.json) · [Northeast data](northeast-source.json) · [Southeast data](southeast-source.json)",
    ]
    if (OUT / "coverage" / "README.md").exists():
        report[2:2] = [
            "[Higher-coverage v36.1 and the third holdout survey](coverage/README.md)",
            "",
        ]
    (OUT / "README.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()

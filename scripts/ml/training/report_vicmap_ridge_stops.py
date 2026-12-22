"""Publish the photo comparison and a content-addressed record of final inference and scoring."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from . import draw_vicmap_ridge_overlap as draw
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .fit_vicmap_ridge_stops import OUT, PARENT
from .notched_surface_corpus import encoded

NAMES = {
    "swiss": "Swiss baseline",
    "vicmap": "Earlier Vicmap",
    "vicmap-checked": "Previous Vicmap junction model",
    "ridge-stops": "First endpoint retrain",
    "overlap-stops": "Revised ridge stop",
}
SETS = {
    "human": "6 Mooroolbark roofs with human edits",
    "ch-check": "67 historical surveyed roofs",
    "prior128": "128 additional historical surveyed roofs",
    "ch-stop-fresh": "32 surveyed roofs first used for the initial retrain",
    "ch-overlap-fresh": "40 surveyed roofs reserved for the final model",
    "check": "2 earlier local AI checks",
    "added-check": "2 additional local AI checks",
}


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def figure(f):
    im = Image.open(sources.bound(PARENT, "vicmap/" + f["id"] + ".png"))
    fig, axs = plt.subplots(
        1, 4, figsize=(13.2, 3.52), gridspec_kw=dict(width_ratios=[1.13, 1, 1, 1])
    )
    bg = "#f8f7f2"
    ink = "#163831"
    human = "#ffdb78"
    trace = "#44f1e0"
    fig.patch.set_facecolor(bg)
    for ax in axs:
        ax.imshow(im, interpolation="nearest")
        ax.set_axis_off()
    bounds = (146, 104, 201, 166)
    axs[0].add_patch(
        Rectangle(
            bounds[:2], bounds[2] - bounds[0], bounds[3] - bounds[1], fill=False, ec=human, lw=1.6
        )
    )
    for ax in axs[1:]:
        ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[3], bounds[1]))
    mark = np.array(f["mark"])
    for ax, a in zip(axs[2:], ("vicmap-checked", "overlap-stops"), strict=True):
        p = np.array(f[a]["endpoint"]["points"])
        ax.plot(*p.T, color="#16312b", lw=3.9)
        ax.plot(*p.T, color=trace, lw=2.2)
        ax.scatter(*p[0], s=43, c=trace, edgecolors="#102e29", linewidth=1.2, zorder=3)
        ax.plot(*mark.T, color=human, lw=1.7, dashes=(2, 2))
        ax.scatter(*mark[0], s=105, facecolors="none", edgecolors="#27302a", linewidth=3, zorder=4)
        ax.scatter(*mark[0], s=105, facecolors="none", edgecolors=human, linewidth=1.6, zorder=5)
    for ax, t in zip(
        axs,
        ["29 Cambridge Road", "Native Vicmap pixels", "Previous ridge", "Revised ridge"],
        strict=True,
    ):
        ax.set_title(t, loc="left", color=ink, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.012, right=0.991, bottom=0.17, top=0.87, wspace=0.075)
    for ax, label in zip(
        axs,
        [
            "Box shows the wing",
            "11.8 cm per source pixel",
            f"{f['vicmap-checked']['endpoint']['upperOverrunM']:.2f} m beyond the signed bend",
            f"{f['overlap-stops']['endpoint']['upperOverrunM']:.2f} m beyond the signed bend",
        ],
        strict=True,
    ):
        fig.text(ax.get_position().x0, 0.10, label, fontsize=9, color=ink)
    fig.text(
        0.013,
        0.025,
        "Gold dashed line and open circle show the registered human edit. Teal shows the model. Both overlays use the same native pixels and scale.",
        fontsize=8.5,
        color="#3f5750",
    )
    fig.savefig(OUT / "29-cambridge-ridge-stop.png", dpi=146, facecolor=bg)
    plt.close(fig)


def report():
    s, f = read("scores"), read("cambridge")
    official = read("fieldwork")
    new, prev = f["overlap-stops"], f["vicmap-checked"]
    e, b = new["endpoint"], prev["endpoint"]
    stage = read("training")
    ds = read("distance-training")
    joined = read("overlap-training")
    cal = read("overlap-calibration")
    probes = cal["metrics"]["local"][cal["selected"]]
    figure(f)
    content = [
        "# 29 Cambridge Road and the remaining long roof lines",
        "",
        f"The revised native Vicmap drawing covers {new['match']['coveredM']:.2f} m of the {new['match']['markedM']:.2f} m signed ridge. Its upper overrun fell from {b['upperOverrunM']:.2f} m to {e['upperOverrunM']:.2f} m. The drawn length fell from {b['drawnM']:.2f} m to {e['drawnM']:.2f} m. The lower endpoint stayed fixed. [Editable Fieldwork proposal]({official['url']})",
        "",
        "![The same native Vicmap roof before and after the endpoint correction](29-cambridge-ridge-stop.png)",
        "",
        "## What stopped the model",
        "",
        "The previous ridge came within 0.36 m of the interior of another predicted crest. The nearest endpoint of that crest was 0.89 m away. The earlier rule treated proximity to the interior as a fixed junction. The new model checks whether two same-kind traces overlap along their length. It learns how much of that overlap belongs to the returning ridge. It preserves the eave end and protects connected geometry. On this roof the two predictions overlapped for 2.04 m and the model shortened the returning ridge by 1.06 m. The second marked ridge at this bend is still missed.",
        "",
        f"The revised tip is {e['upperAcrossM']:.2f} m to the side of the signed axis and {e['upperPointErrorM']:.3f} m from the signed endpoint in two dimensions. I could follow the diagonal cap on the native photograph. Its precise turn toward the main roof is faint. Three centered image windows of 29, 45 and 65 pixels each put the historical feature four native pixels left and nine down. That is 1.16 m of local displacement. The whole-roof check found 21 agreeing landmarks and four agreeing quadrants. The revised endpoint is {f['native']['distanceToPhotoTransferredEstimateM']['overlap-stops']:.2f} m from that photo-transferred estimate, compared with {f['native']['distanceToPhotoTransferredEstimateM']['vicmap-checked']:.2f} m previously. The image-derived location still needs a native human mark. The official comparisons use the original signed coordinates. The case is open for human review. [Endpoint measurements and image checks](cambridge.json)",
        "",
        "## Training and confirmation",
        "",
        f"The endpoint model learned from {stage['nativeUsed']} independent native Vicmap roofs with AI-reviewed marks and {stage['surveyUsed']} surveyed roofs. The first pass compared {stage['samples']:,} possible stop locations. A distance regressor then learned from {ds['samples']:,} examples. The final overlapping-ridge model used {joined['samples']:,} paired examples from {len(joined['roofs'])} roofs within the fitting split. Training included perturbed observations around measured junctions, intact endpoints and {joined['groups']['observed model pair']} pairs of real model traces. Augmented examples can share one physical junction. Group validation excludes shared local photos and tiles and excludes fitting survey cells from confirmation. Reports identify the two small local AI checks separately from human marks.",
        "",
        f"Calibration used 139 separate roofs. The final rule applies to an overlapping ridge newly recovered by the junction model. It changed the drawing of one human-edited Cambridge roof and one of the 67 earlier survey roofs. It made zero edits on the final 40 surveyed roofs. Those 40 are different roofs in the same two held-out survey cells as the first 32. In the development probe the unrestricted correction worsened the mean error on five real local trace pairs from {probes['empiricalBase'] / probes['empiricalN']:.2f} m to {probes['empiricalError'] / probes['empiricalN']:.2f} m. The final rule did not fire on those local development drawings. This experimental version needs additional native human edits of real overlapping crests before broader use. [Development checks](overlap-calibration.json)",
        "",
        "## Before and after",
        "",
        "One-to-one typed matches use the same distance, angle and overlap rules for every arm. Covered length includes partial geometry. Five of the six local human edits are partial. An unmatched drawing on those five roofs can be unverified. The international survey sets have complete typed references.",
        "",
    ]
    for k, name in SETS.items():
        content += [
            "### " + name,
            "",
            "| Model | Misses | Confirmed false lines | Marked length covered | Full lines | Unverified |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for a, n in NAMES.items():
            q = s[k][a]
            content.append(
                f"| {n} | {q['missed']} / {q['marked']} | {q['confirmedFalse']} | {q['coveredM']:.2f} / {q['markedM']:.2f} m | {q['full']} | {q['unverifiedDrawn']} |"
            )
        content.append("")
    content += [
        "## The 30 other long lines",
        "",
        "All 30 were rescored against the final drawing. Together they have 136.31 m of marks. Swiss covers 13.93 m and both Vicmap controls and the revised model cover 20.42 m. None reaches the typed one-to-one match threshold. Eleven lack a matching raw candidate. Sixteen have a raw candidate that falls out before the shortlist. Two reach the shortlist with another fold type. At 24 Cambridge Road the 5.18 m valley reaches the shortlist with the correct type. Its candidate conflicts with an existing ridge and an existing valley. The current junction selector handles one conflict at a time, so this case never reaches its final decision. [All 31 line records](long-lines.json) · [Individual roof scores](per-roof.csv)",
        "",
        "## Reproduce the native drawing",
        "",
        "Run from the project root in the roof training environment. The command reads the native chip and produces the final lines in original image pixels.",
        "",
        "```sh",
        "python -m scripts.ml.training.draw_vicmap_ridge_overlap predict " + f["id"],
        "```",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(content))


def archive():
    p = read("cambridge")
    final = next(
        r
        for r in corpus.records(OUT / "overlap-drawings.jsonl")
        if r["arm"] == "overlap-stops" and r["id"] == p["id"]
    )
    replay = draw.predict(p["id"])
    if any(replay[k] != final[k] for k in ("lines", "edits", "chip", "g")) or draw.bound() != read(
        "overlap-seal"
    ):
        raise ValueError("End-to-end inference does not reproduce the published drawing")
    corpus.save(
        OUT / "replay.json",
        dict(
            id=p["id"],
            chip=final["chip"],
            edits=final["edits"],
            lineCount=len(final["lines"]),
            matchesFrozenDrawing=True,
        ),
    )
    files = {
        x.name: x
        for x in OUT.iterdir()
        if x.is_file() and x.name not in ("run.json", "station-only-development.json")
    }
    ml = Path(__file__).resolve().parents[1]
    for name in ("vicmap_ridge_stops", "vicmap_stop_distance", "vicmap_ridge_overlap"):
        files["recipe/" + name + ".py"] = ml / (name + ".py")
    for name in (
        "fit_vicmap_ridge_stops",
        "fit_vicmap_stop_distance",
        "fit_vicmap_ridge_overlap",
        "draw_vicmap_ridge_stops",
        "draw_vicmap_ridge_overlap",
        "evaluate_vicmap_ridge_stops",
        "fieldwork_vicmap_ridge_stop",
        "report_vicmap_ridge_stops",
    ):
        files["recipe/" + name + ".py"] = ml / "training" / (name + ".py")
    files["recipe/test_vicmap_ridge_stops.py"] = ml / "tests/test_vicmap_ridge_stops.py"
    data = dict(
        schema=1,
        series="vicmap-ridge-stops",
        parent=PARENT.name,
        parentManifest=old.sha(PARENT / "manifest.json"),
        files={k: old.sha(v) for k, v in files.items()},
    )
    uid = corpus.digest(encoded(data))[:16]
    data["run"] = uid
    dest = PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "archive"
            stage.mkdir()
            for n, file in files.items():
                out = stage / n
                out.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(file, out)
            (stage / "manifest.json").write_bytes(encoded(data))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(data) or any(
        old.sha(dest / n) != v for n, v in data["files"].items()
    ):
        raise ValueError("Invalid archived run")
    corpus.save(OUT / "run.json", data)
    print("Verified final native replay and archive", uid, flush=True)


if __name__ == "__main__":
    report()
    archive()

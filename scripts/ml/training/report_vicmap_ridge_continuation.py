"""Render the source-pixel evidence and freeze the tested Greenville ridge proposal."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import finish_vicmap_canopy_ridge as finish
from . import learn_vicmap_ridge_continuation as trial
from .evaluate_vicmap_ridge_continuation import FOCUS
from .notched_surface_corpus import encoded

FIGURE = "7-greenville-tree-end.png"


def figure(focus):
    photo = trial.corpus.WORK / "chips" / (FOCUS + ".png")
    if trial.fit.old.sha(photo) != focus["chip"]:
        raise ValueError("Native image does not match the measured drawing")
    with Image.open(photo) as f:
        im = np.array(f.convert("RGB"))
    native = next(
        r for r in trial.corpus.records(trial.fit.old.parent("corpus.jsonl")) if r["id"] == FOCUS
    )
    ring = np.asarray(native["rings"][0])
    old = np.array(focus["before"]["points"])
    new = np.array(focus["after"]["points"])
    mark = np.array(focus["reference"])
    rear = int(np.argmax(old[:, 1]))
    gold, coral, aqua, pink = "#ffce69", "#ff9f7f", "#70f0df", "#feb3ec"
    dark, ink, paper = "#18332f", "#354b45", "#f7f6ee"
    crop = (32, 99, 144, 203)
    fig = plt.figure(figsize=(13.4, 5.35), facecolor=paper)
    fig.text(0.026, 0.93, "7 Greenville Street", fontsize=22, color=dark, fontweight="bold")
    fig.text(
        0.026,
        0.866,
        "The central ridge continues past the tree-side bend in the mapped outline.",
        fontsize=13.0,
        color=ink,
    )
    grid = fig.add_gridspec(
        1,
        4,
        left=0.026,
        right=0.983,
        bottom=0.22,
        top=0.77,
        wspace=0.08,
        width_ratios=[0.87, 1, 1, 1],
    )
    names = ["Whole roof", "Tree-side end", "Earlier model", "Revised model"]
    outline = [pe.Stroke(linewidth=3.0, foreground="#15332efa"), pe.Normal()]
    for j, title in enumerate(names):
        ax = fig.add_subplot(grid[0, j])
        ax.set_facecolor(paper)
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, loc="left", pad=9, fontsize=12.5, fontweight="bold", color=ink)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if j == 0:
            ax.set_xlim(10, 164)
            ax.set_ylim(211, 13)
            ax.add_patch(
                Rectangle(
                    (crop[0], crop[2]),
                    crop[1] - crop[0],
                    crop[3] - crop[2],
                    fill=False,
                    edgecolor=gold,
                    lw=1.6,
                )
            )
            continue
        ax.set_xlim(*crop[:2])
        ax.set_ylim(crop[3], crop[2])
        if j == 1:
            continue
        if j == 2:
            boundary = np.vstack([ring, ring[:1]])
            ax.plot(*boundary.T, c=gold, lw=1.05, ls=(0, (4, 2)), alpha=0.93)
            ax.plot(*old.T, c=coral, lw=2, path_effects=outline)
            ax.plot(*old[rear], "s", ms=5.6, color=coral, mec=dark)
            continue
        eave = np.array(focus["accepted"][0]["inferredEavePixels"])
        ax.plot(*eave.T, c=gold, lw=1.6, ls=(0, (3, 2)), path_effects=outline)
        ax.plot(*new.T, c=aqua, lw=2.1, path_effects=outline)
        ax.plot(*old[rear], "s", ms=4.3, mfc=coral, mec=dark)
        ax.plot(*mark[np.argmax(mark[:, 1])], "D", ms=5.2, mfc=pink, mec=dark)
        ax.plot(*new[rear], "o", ms=7.1, mfc=dark, mec=aqua, mew=1.8)
    handles = [
        Line2D([], [], marker="s", ms=7, ls="", mfc=coral, mec=dark, label="Earlier model stop"),
        Line2D([], [], marker="D", ms=6.4, ls="", mfc=pink, mec=dark, label="Earlier human mark"),
        Line2D(
            [], [], marker="o", ms=8, ls="", mfc=dark, mec=aqua, mew=1.8, label="Proposed ridge end"
        ),
        Line2D([], [], color="#9b6c20", lw=1.6, ls="--", label="Rear eave projected under foliage"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        ncol=4,
        frameon=False,
        fontsize=10.5,
        columnspacing=2,
        labelcolor=ink,
    )
    fig.text(
        0.026, 0.04, "Archived Vicmap aerial  ·  0.118 m per source pixel", color=ink, fontsize=9.4
    )
    fig.savefig(trial.OUT / FIGURE, dpi=135, facecolor=paper)
    plt.close(fig)


def report(f):
    old, new = f["before"], f["after"]
    marks = new["measured"]["markedM"]
    a, b = old["measured"]["coveredM"], new["measured"]["coveredM"]
    tree = f["accepted"][0]
    clear = f["exposedEnds"][0]
    doc = trial.read(trial.OUT / "fieldwork.json")
    s = trial.read(finish.OUT / "scores.json")
    train = trial.read(trial.OUT / "training.json")
    strials = trial.read(trial.OUT / "stress.json")
    stress = strials["groups"]
    n_cut = sum(stress[key]["tips"] for key in ("beside", "covered"))
    n_fixed = sum(stress[key]["withinHalfAfter"] for key in ("beside", "covered"))
    ends = trial.read(finish.OUT / "exposed-end-controls.json")
    stop, shortened = ends["metrics"]["true-stop"], ends["metrics"]["shortened"]
    parts = [
        "# The tree-side ridge at 7 Greenville Street",
        f"The revised model draws one {new['drawnM']:.2f} m ridge. It extends {tree['distanceM']:.2f} m toward the rear and {clear['distanceM']:.2f} m toward the street. Coverage of the {marks:.2f} m human line went from {a:.2f} m to {b:.2f} m. [Open the native Vicmap proposal in Fieldwork]({doc['url']})",
        f"![Original aerial, earlier ridge and proposed rear endpoint]({FIGURE})",
        "## What the aerial shows",
        f"The previously fitted outline cuts diagonally across the rear roof beside the tree. The ridge continues straight through that cut, with the same dark and light faces on either side. The new model intersects that axis with the adjoining rear eave. On the native photo the last part of that intersection is partly hidden. The proposed tip is {f['after']['treeTipAlongHumanM']:.2f} m beyond the previous human tip when measured along the human line. Fieldwork keeps the earlier annotation and the inferred endpoint in separate proposals.",
        f"At the opposite end, the mapped boundary lies {clear['outlineGapM']:.2f} m ahead of the old tip. A transverse brightness edge spans both roof faces {clear['distanceM']:.2f} m ahead. An independently trained endpoint model supports that edge. The new street tip lands there.",
        "## Whole-roof comparison",
        "Both versions use identical native pixels and frozen reference lines. Counts include ridges, hips and valleys. The six local roofs have 83 marked lines. Five have partial annotations, so the false-line column counts confirmed errors. The Swiss surveys have complete references for these fold types.",
    ]
    table = [
        "| Roofs | Missed marks | Confirmed false lines | Marked length covered | Full-length matches |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, title in (
        ("human", "6 Mooroolbark human reviews"),
        ("previous-surveys", "751 previously evaluated surveys"),
        ("fresh-survey", "75 fresh surveys"),
    ):
        p, q = s[key]["before"], s[key]["after"]
        table.append(
            f"| {title} | {p['missed']:,} → {q['missed']:,} | {p['confirmedFalse']:,} → {q['confirmedFalse']:,} | {p['coveredM']:,.2f} → {q['coveredM']:,.2f} m | {p['full']} → {q['full']} |"
        )
    parts.append("\n".join(table))
    parts += [
        "A full-length match requires 90% agreement in both directions. The revised Greenville line covers the full earlier edit, but the edit covers only 89.7% of the longer drawing. This accounts for the single lost full-length match in the local results. The inferred rear end needs a human check.",
        "The original Swiss model missed 72 local marks, had 61 confirmed false lines and covered 85.45 m on the same six roofs. [Earlier frozen comparisons](../vicmap-fold-rescue/README.md)",
        "## Separate training and controlled tests",
        f"The canopy model learned from {train['examples']:,} candidate endpoints on {len(train['roofs'])} contributing roofs among {train['eligibleRoofs']} training roofs. The positive examples use surveyed or marked ridges with controlled cuts and simulated foliage. Real candidate endpoints and simulated true stops supply negatives. A separate group of 261 development roofs selected the acceptance rule. The site under review and its human edit were excluded from fitting and selection. Each inferred end carries its source evidence. [Training record](training.json) · [Frozen roof assignments](enrollment.json)",
        f"On the {strials['roofs']} fresh surveyed photographs, controlled tests shortened {n_cut} true ridge ends and introduced canopy beside or across the line. The new model brought {n_fixed} to within 0.50 m of the surveyed end. It preserved {stress['intact-junction']['withinHalfAfter']} of {stress['intact-junction']['tips']} existing hip junctions. It also extended {stress['true-stop']['extended']} of {stress['true-stop']['tips']} true stops and {stress['false-crease']['extended']} of {stress['false-crease']['tips']} simulated false creases. These tests measure behavior under a constructed obstruction. [Canopy test results](stress.json)",
        f"The opposite-end check used {len(ends['photos'])} further, disjoint surveyed photographs. Of {shortened['ends']} deliberately shortened ends, {shortened['improved']} moved at least 0.12 m closer and none worsened by that amount. The check incorrectly extended {stop['adjusted']} of {stop['ends']} true stops, by a combined {stop['afterM']:.2f} m. These rates support using the model as a review proposal. [Photographed-eave test results](paired-end/exposed-end-controls.json)",
        "The native prediction can be reproduced from the repository root in the roof training environment.",
        "```sh\npython -m scripts.ml.training.finish_vicmap_canopy_ridge predict 4fa078ff5ac6a8d4\n```",
        "[Per-roof results](paired-end/per-roof.csv) · [Measured Greenville endpoints](paired-end/greenville.json) · [Fieldwork receipt](fieldwork.json)",
    ]
    (trial.OUT / "README.md").write_text("\n\n".join(parts) + "\n")


def archive():
    ml = Path(__file__).resolve().parents[1]
    files = {
        p.relative_to(trial.OUT).as_posix(): p
        for p in trial.OUT.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    recipes = [
        ml / "vicmap_ridge_continuation.py",
        ml / "vicmap_visible_ridge_end.py",
        ml / "tests/test_vicmap_ridge_continuation.py",
        *(
            ml / "training" / (n + ".py")
            for n in (
                "vicmap_canopy_trials",
                "learn_vicmap_ridge_continuation",
                "finish_vicmap_canopy_ridge",
                "evaluate_vicmap_ridge_continuation",
                "fieldwork_vicmap_ridge_continuation",
                "report_vicmap_ridge_continuation",
            )
        ),
    ]
    files.update({"recipe/" + p.name: p for p in recipes})
    files["source/" + FOCUS + ".png"] = trial.corpus.WORK / "chips" / (FOCUS + ".png")
    files["exposed-end-model/stop-weights.npz"] = finish.learned.OUT / "stop-weights.npz"
    files["exposed-end-model/training.json"] = finish.learned.OUT / "training.json"
    manifest = dict(
        schema=1,
        series="vicmap-canopy-ridge",
        parent=trial.PARENT.name,
        parentManifest=trial.fit.old.sha(trial.PARENT / "manifest.json"),
        files={k: trial.fit.old.sha(p) for k, p in files.items()},
    )
    uid = trial.corpus.digest(encoded(manifest))[:16]
    manifest["run"] = uid
    dest = trial.PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp) / "archive"
            stage.mkdir()
            for name, src in files.items():
                output = stage / name
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, output)
            (stage / "manifest.json").write_bytes(encoded(manifest))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(manifest) or any(
        trial.fit.old.sha(dest / name) != digest for name, digest in manifest["files"].items()
    ):
        raise ValueError("Archived run differs from its frozen evidence")
    trial.corpus.save(trial.OUT / "run.json", manifest)
    print("Verified", uid, flush=True)


if __name__ == "__main__":
    if trial.bindings() != trial.read(trial.OUT / "seal.json") or finish.bindings() != trial.read(
        finish.OUT / "seal.json"
    ):
        raise ValueError("Unsealed evaluation")
    f = trial.read(finish.OUT / "greenville.json")
    figure(f)
    report(f)
    archive()

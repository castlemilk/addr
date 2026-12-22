"""Verify the native replay, illustrate the measured valley and archive the frozen comparison."""

import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from shapely.geometry import Point

from . import evaluate_vicmap_valley_conflicts as evaluation
from . import guard_vicmap_valley_span as guard
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .notched_surface_corpus import encoded
from .vicmap_valley_conflict_data import OUT, PARENT

ARMS = {
    "swiss": "Swiss",
    "vicmap": "Earlier Vicmap",
    "previous": "Previous Vicmap",
    "guarded": "Revised Vicmap",
}
COHORTS = {
    "human": "Mooroolbark human edits",
    "historical-survey": "267 previously evaluated survey roofs",
    "all-new-survey": "252 newly enrolled survey roofs",
    "ch-span-fresh": "Final 54 of the 252 survey roofs",
}


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def verify(focus):
    evaluation.sanity()
    uid = focus["id"]
    ref = focus["results"]["guarded"]
    photo = corpus.WORK / "chips" / (uid + ".png")
    final = next(
        r
        for r in corpus.records(OUT / "span-drawings.jsonl")
        if r["arm"] == "guarded" and r["id"] == uid
    )
    replay = guard.predict(uid)
    if any(
        replay[k] != final[k] for k in ("lines", "edits", "chip", "g")
    ) or guard.bindings() != read("span-seal"):
        raise ValueError("Native inference did not reproduce the final frozen drawing")
    if ref["registeredPhoto"] != old.sha(photo) or final["chip"] != old.sha(photo):
        raise ValueError(
            "Original aerial and registered human reference do not share the same frame"
        )
    e = ref["matchingEdit"]
    target = np.asarray(ref["reference"])
    predicted = np.asarray(e["valley"]["points"])
    axis = target[0] - target[1]
    along = (predicted - target[1]) @ (axis / np.linalg.norm(axis)) * ref["g"]
    older = next(
        r
        for r in corpus.records(OUT / "drawings.jsonl")
        if r["arm"] == "previous" and r["id"] == uid
    )
    changed = [
        i for i, (a, b) in enumerate(zip(older["lines"], final["lines"], strict=True)) if a != b
    ]
    if (
        changed != [e["duplicateIndex"]]
        or e["crossBefore"] != e["crossAfter"]
        or along[1] < ref["signed"]["markedM"]
        or abs(along[0] - (ref["signed"]["markedM"] - ref["signed"]["coveredM"])) > 0.002
    ):
        raise ValueError("Recheck the end of the valley and the retained ridge before reporting")
    row = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid)
    _, roof, metres_per_pixel = field.photo_roof("predict", row)
    corpus.save(
        OUT / "replay.json",
        {
            "id": uid,
            "chip": final["chip"],
            "lineCount": len(final["lines"]),
            "changedLineIndices": changed,
            "registeredRidgeEndShortfallM": float(along[0]),
            "eaveDistanceM": float(roof.boundary.distance(Point(predicted[1])) * metres_per_pixel),
            "ridgeRetained": True,
            "matchesFrozenDrawing": True,
            "edits": final["edits"],
        },
    )
    return photo


def figure(photo, focus):
    r = focus["results"]["guarded"]
    e = r["matchingEdit"]
    previous = focus["results"]["previous"]["signed"]
    rc = np.asarray(r["reference"])
    ridge = np.asarray(e["crossAfter"]["points"])
    warm, screen, model, human, crest = "#f7f6f0", "#18332f", "#55f3de", "#ffe596", "#ff9168"
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 4.4))
    fig.patch.set_facecolor(warm)
    with Image.open(photo) as im:
        for ax in axes:
            ax.imshow(im, interpolation="nearest")
            ax.set_axis_off()
    x0, x1, y0, y1 = 96, 154, 73, 131
    axes[0].add_patch(
        Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=human, linewidth=1.7)
    )
    for ax in axes[1:]:
        ax.set(xlim=(x0, x1), ylim=(y1, y0))
    for ax, fold in zip(axes[2:], (e["duplicate"], e["valley"]), strict=True):
        points = np.asarray(fold["points"])
        for xy, color in ((ridge, crest), (points, model)):
            ax.plot(*xy.T, color="#183334", lw=4.1, solid_capstyle="round")
            ax.plot(*xy.T, color=color, lw=2.1, solid_capstyle="round")
        ax.plot(*rc.T, color="#3c3828", lw=2.8, dashes=(2, 2))
        ax.plot(*rc.T, color=human, lw=1.5, dashes=(2, 2))
        ax.scatter(*rc[1], facecolors="none", edgecolors=human, s=62, linewidths=1.25, zorder=5)
    axes[3].scatter(*e["node"], c=model, s=32, linewidths=1.0, edgecolors="#143c35", zorder=6)
    fig.subplots_adjust(left=0.025, right=0.979, top=0.77, bottom=0.22, wspace=0.10)
    headings = ("Whole property", "Native aerial", "Previous Vicmap", "Revised Vicmap")
    captions = (
        "Right-hand roof return in the box",
        f"{100 * r['g']:.1f} cm per original pixel",
        f"{previous['coveredM']:.2f} m of the human valley covered",
        f"{r['signed']['coveredM']:.2f} m of the human valley covered",
    )
    for ax, h, cap in zip(axes, headings, captions, strict=True):
        ax.set_title(h, loc="left", fontweight="bold", color=screen, fontsize=11)
        fig.text(ax.get_position().x0, 0.168, cap, fontsize=9, color=screen)
    fig.text(0.025, 0.925, "24 Cambridge Road", weight="bold", color=screen, fontsize=21)
    fig.text(
        0.025,
        0.855,
        "The right-hand valley and the short ridge it meets",
        color=screen,
        fontsize=12,
    )
    handles = [
        Line2D([], [], color="#087f75", lw=3, label="Model valley (teal)"),
        Line2D([], [], color=crest, lw=3, label="Model ridge (coral)"),
        Line2D([], [], color="#a17a1f", lw=2, dashes=(2, 2), label="Human valley (gold dashes)"),
        Line2D(
            [],
            [],
            color="#816419",
            marker="o",
            markerfacecolor="none",
            linestyle="none",
            label="Human valley end at ridge",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.018),
        frameon=False,
        ncol=4,
        fontsize=9,
        handlelength=2.2,
        columnspacing=2.2,
        labelcolor=screen,
    )
    fig.savefig(OUT / "24-cambridge-valley.png", dpi=150, facecolor=warm)
    plt.close(fig)


def report(focus):
    scores, ledger, fw = read("scores"), read("long-lines"), read("fieldwork")
    train, attach, guard_card = read("training"), read("attachment-training"), read("span-policy")
    f = focus["results"]["guarded"]
    old_score, score = focus["results"]["previous"]["signed"], f["signed"]
    remain = ledger["cohorts"]["outstanding30"]
    replay = read("replay")
    prior_ledger = json.loads(sources.bound(PARENT, "long-lines.json").read_bytes())
    missed = {
        (q["id"], q["mark"])
        for q in ledger["records"]
        if q["outstanding"] and not q["arms"]["guarded"]["matched"]
    }
    reasons = Counter(
        q["candidate"]["reason"] for q in prior_ledger["records"] if (q["id"], q["mark"]) in missed
    )
    parts = [
        "# 24 Cambridge Road and the 30 long roof lines",
        f"The revised model draws one {f['drawnLengthM']:.2f} m valley at the right-hand roof return and joins it to the short ridge. Scored coverage of the {score['markedM']:.2f} m human valley rose from {old_score['coveredM']:.2f} m to {score['coveredM']:.2f} m ({100 * score['coveredM'] / score['markedM']:.1f}%). At the ridge, the model valley ends {replay['registeredRidgeEndShortfallM']:.2f} m short along the human mark. The eave endpoint is {replay['eaveDistanceM']:.2f} m from the fitted roof boundary. Both ends are open for human review on the native Vicmap photograph. [Editable Fieldwork drawing]({fw['url']})",
        "![The original aerial and the same roof corner before and after joining the valley to the ridge](24-cambridge-valley.png)",
        "## What changed",
        "The old drawing already had a diagonal valley. It lay outside the scoring tolerance for this human mark. The stronger photographic candidate lay alongside it and crossed the interior of a short ridge. The old selector dropped candidates with two conflicts. The revised selector can replace the existing valley and stop it on the ridge in a single operation. Only one of the roof’s 20 lines changed. The shared junction is exact to drawing precision. The final valley falls below the 90% overlap required for a full-length match. [Endpoint measurements](cambridge.json) · [Native replay](replay.json)",
        f"The first model trained on {train['alternatives']:,} possible drawings from {len(train['fitRoofs'])} separate roofs, including {train['nativeRoofs']} native Vicmap roofs. It kept the old valley on this case. A second classifier learned from {attach['samples']:,} possible segments on {len(attach['roofs'])} roofs, including {attach['nativeRoofs']} local roofs. It checks for an inward eave corner, contrast on each side of the seam and a possible connection to another fold. The two training sets overlap. The data included real model lines, survey marks, partial local AI annotations and perturbed examples. The {attach['positives']:,} positive and {attach['negatives']:,} negative examples include multiple alternatives from the same roof.",
        f"An early version shortened a valid surveyed valley and lost {scores['historical-survey']['previous']['coveredM'] - scores['historical-survey']['attachment']['coveredM']:.2f} m of measured coverage. Fitting and calibration on separate roofs selected a safeguard that requires stronger image evidence before shortening a valley by more than 0.80 m. It restored that coverage and one full match while keeping the Cambridge change. Calibration used {guard_card['devRoofs']} roofs. Only two examples of the span decision in fitting and calibration came from unmodified model drawings. The remaining span examples were controlled variations. [Span evidence and calibration](span-policy.json)",
        "## Held-out comparisons",
        "The same registered marks and one-to-one matching rules score each final drawing by fold type. Covered metres also credit partial lines. Five of the six local human reviews are partial. Unmatched lines on those five roofs can remain unverified. The survey roofs have complete references. The earlier and previous Vicmap controls are the native fold model and the subsequent ridge-end model, respectively.",
    ]
    for key, title in COHORTS.items():
        lines = [
            f"### {title}",
            "",
            "| Model | Misses | Confirmed false lines | Marked length covered | Full lines | Unverified drawings |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for a, label in ARMS.items():
            q = scores[key][a]
            lines.append(
                f"| {label} | {q['missed']} / {q['marked']} | {q['confirmedFalse']} | {q['coveredM']:,.2f} / {q['markedM']:,.2f} m | {q['full']} | {q['unverifiedDrawn']} |"
            )
        parts.append("\n".join(lines))
    parts.extend(
        [
            "The 252 new Swiss survey roofs entered in three groups of 108, 90 and 54. Each has its own roof and image. Their 18 survey cells were excluded from training and calibration. Only the last 54 were first scored after the shortening safeguard was fixed. On those 54 it changed one drawing and produced the same aggregate scores as previous Vicmap. The four local roofs with only AI checks are reported separately under `check` and `added-check`. [All cohorts and intermediate versions](scores.json) · [Per-roof results](per-roof.csv)",
            "## Remaining long lines",
            f"Across the 30 previously missed lines, missed matches fell from {remain['previous']['missed']} to {remain['guarded']['missed']}. Covered length rose from {remain['previous']['coveredM']:.2f} m to {remain['guarded']['coveredM']:.2f} m of {remain['guarded']['markedM']:.2f} m. The already recovered 29 Cambridge ridge still matches. Of the 29 remaining misses, the earlier model generated no matching candidate for {reasons['no matching raw candidate']}, dropped candidates before the shortlist for {reasons['raw candidate only']}, and shortlisted a different fold type for {reasons['shortlist has another type']}. The final local gain came from 24 Cambridge. A wider gain over the previous model on the surveyed roofs has yet to be demonstrated. [All 31 original lines](long-lines.json)",
            "## Reproduce the final drawing",
            "From the repository root, run the following command in the roof training environment. The output gives both ends of each line in the original native pixels.",
            "```sh\npython -m scripts.ml.training.guard_vicmap_valley_span predict "
            + focus["id"]
            + "\n```",
        ]
    )
    (OUT / "README.md").write_text("\n\n".join(parts) + "\n")


def archive(photo):
    ml = Path(__file__).resolve().parents[1]
    files = {p.name: p for p in OUT.iterdir() if p.is_file() and p.name != "run.json"}
    files["vicmap/" + photo.name] = photo
    for name in ("vicmap_valley_conflicts", "vicmap_valley_attachments"):
        files["recipe/" + name + ".py"] = ml / (name + ".py")
    names = (
        "vicmap_valley_conflict_data",
        "vicmap_valley_attachment_data",
        "vicmap_valley_alternates",
        "fit_vicmap_valley_conflicts",
        "fit_vicmap_valley_attachments",
        "draw_vicmap_valley_conflicts",
        "draw_vicmap_valley_attachments",
        "guard_vicmap_valley_span",
        "evaluate_vicmap_valley_conflicts",
        "fieldwork_vicmap_valley_conflicts",
        "report_vicmap_valley_conflicts",
    )
    for name in names:
        files["recipe/" + name + ".py"] = ml / "training" / (name + ".py")
    files["recipe/test_vicmap_valley_conflicts.py"] = ml / "tests/test_vicmap_valley_conflicts.py"
    manifest = dict(
        schema=1,
        series="vicmap-valley-conflicts",
        parent=PARENT.name,
        parentManifest=old.sha(PARENT / "manifest.json"),
        files={k: old.sha(v) for k, v in files.items()},
    )
    uid = corpus.digest(encoded(manifest))[:16]
    manifest["run"] = uid
    dest = PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "archive"
            stage.mkdir()
            for name, source in files.items():
                target = stage / name
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source, target)
            (stage / "manifest.json").write_bytes(encoded(manifest))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(manifest) or any(
        old.sha(dest / name) != sha for name, sha in manifest["files"].items()
    ):
        raise ValueError("Archived file differs from its recorded signature")
    corpus.save(OUT / "run.json", manifest)
    print("Verified final native replay and archive", uid, flush=True)


if __name__ == "__main__":
    focus = read("cambridge")
    photo = verify(focus)
    figure(photo, focus)
    report(focus)
    archive(photo)

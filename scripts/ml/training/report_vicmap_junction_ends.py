"""Render the actual saved Cambridge ridge and archive the separate-roof training and comparisons."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .. import vicmap_junction_ends as model
from . import evaluate_vicmap_junction_ends as judge
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .bench_roof_line_field import accumulated
from .notched_surface_corpus import encoded
from .vicmap_junction_sources import OUT, PARENT

NAMES = {
    "swiss": "Swiss baseline",
    "vicmap": "Earlier Vicmap",
    "vicmap-primary": "Junction model before the final check",
    "vicmap-checked": "Final Vicmap junction model",
    "swiss-checked": "Swiss with the same junction model",
}
COHORTS = {
    "human": "Six local roofs with human edits",
    "check": "Two earlier local AI checks",
    "added-check": "Two later local AI checks",
    "ch-check": "67 previously benchmarked Swiss roofs",
    "ch-fresh": "First 64 new surveyed roofs",
    "ch-additional": "Second 64 surveyed roofs in separate regions",
    "pooled": "All 128 new surveyed roofs",
}


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def figure():
    info = read("cambridge")
    target = info["comparison"]["vicmap-checked"]
    action = target["nodeEdit"]
    if not target["signed"]["matched"] or not action:
        raise ValueError("Expected matched final ridge for the requested comparison")
    path = np.array(target["signed"]["drawn"])
    human = np.array(target["target"])
    hip = np.array(action["inherited"]["points"])
    node = np.array(action["junction"])
    photo = Image.open(corpus.WORK / "chips" / (info["id"] + ".png"))
    focus = np.concatenate((path, human, hip))
    low = focus.min(0) - [10, 10]
    high = focus.max(0) + [10, 10]
    centre = (high + low) / 2
    span = max(high - low)
    lo = centre - span / 2
    hi = centre + span / 2
    fig, axs = plt.subplots(
        1, 4, figsize=(14, 4.25), gridspec_kw=dict(width_ratios=[1.21, 1, 1, 1])
    )
    fig.patch.set_facecolor("#f8f7f2")
    for i, ax in enumerate(axs):
        ax.imshow(photo, interpolation="nearest")
        if i:
            ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
        else:
            ax.add_patch(Rectangle(lo, span, span, fc="none", ec="#ffca53", lw=1.65))
        ax.axis("off")

    def line(ax, xy, c, style="-", w=2):
        ax.plot(*xy.T, style, color="#192a2c", lw=w + 1.4, alpha=0.85)
        ax.plot(*xy.T, style, color=c, lw=w)

    line(axs[2], hip, "#fec866")
    line(axs[3], path, "#31e3d2", w=2.1)
    line(axs[3], human, "#fff4a1", style="--", w=1.1)
    axs[3].scatter(*human.T, s=34, edgecolors="#fff4a1", facecolors="none", linewidth=1.3)
    axs[2].scatter(*node, s=26, edgecolors="white", facecolors="none", linewidth=1)
    titles = ["29 Cambridge Road", "Native Vicmap crop", "Earlier Vicmap", "Final drawing"]
    for ax, t in zip(axs, titles, strict=True):
        ax.set_title(t, loc="left", fontsize=11, pad=8, color="#193731")
    fig.subplots_adjust(left=0.018, right=0.988, top=0.79, bottom=0.15, wspace=0.065)
    fig.text(
        0.018,
        0.915,
        "The 3.43 m ridge at the front roof junction",
        fontsize=19,
        weight="bold",
        color="#153731",
    )
    fig.text(
        0.018,
        0.065,
        "Gold marks the earlier inferred hip. Turquoise shows the saved 4.96 m ridge. Pale dashes and rings locate the 3.43 m human edit.",
        fontsize=10,
        color="#26463c",
    )
    fig.savefig(OUT / "29-cambridge-junction.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def report():
    scores = read("scores")
    cohort = read("cohorts")["summary"]["long"]
    train = read("training")
    probe = read("survey-arm-check")
    fw = read("fieldwork")
    ref = read("cambridge")["comparison"]["vicmap-checked"]
    m = ref["signed"]
    scores["pooled"] = {
        a: accumulated((scores["ch-fresh"][a], scores["ch-additional"][a]))
        for a in scores["ch-additional"]
    }
    p = scores["human"]["vicmap-checked"]
    b = scores["human"]["vicmap"]
    orig = read("policy")
    final = read("acceptance")
    content = [
        "# Which roof line ends at the junction?",
        "",
        f"At 29 Cambridge Road, the final model keeps both sides of the ridge and removes the competing inferred hip. Its saved ridge covers {m['coveredM']:.2f} m of the {m['markedM']:.2f} m human mark. The model draws {ref['drawnM']:.2f} m in total, {ref['drawnM'] - m['markedM']:.2f} m longer than the signed span. The native aerial supports a diagonal crease, but its upper endpoint and any short transverse hip still need a human decision. [Edit the recovered ridge on its original Fieldwork photo]("
        + fw["url"]
        + ").",
        "",
        "![The saved model drawing and the signed edit on the original Vicmap image](29-cambridge-junction.png)",
        "",
        f"On the six local roofs the final drawing changes one of the 31 long misses into a match. Total misses move from {b['missed']} to {p['missed']}, confirmed false lines from {b['confirmedFalse']} to {p['confirmedFalse']} and covered length from {b['coveredM']:.2f} to {p['coveredM']:.2f} m. The 30 remaining long lines are still missing. Both original control drawings and all six-roof metrics reproduce the archived comparisons.",
        "",
        "## Training and the final drawing",
        "",
        f"The new model learned four separate decisions at a crossing, one for each arm. Training used {train['originalLabelledArms']:,} original arm labels on {train['nativeRoofs']} Mooroolbark roofs and {train['roofs'] - train['nativeRoofs']} separately surveyed roofs. Slightly shifted copies brought the fit to {train['trainingArms']:,} examples. On the independent native photos I reviewed 26 crossings on 18 training roofs, marking 92 arm decisions and excluding uncertain arms. No Cambridge evaluation marks or Fieldwork corrections from the six benchmark roofs entered the fit.",
        "",
        "The training observations include real roof junctions, candidate segments extended past known endpoints, and roof texture crossing real folds. An incomplete local annotation supplies an absent-arm label only when there is explicit negative evidence. Some marks came from AI interpretation of the aerial. Swiss labels came from the surveyed geometry. The model uses the native image contrast and texture along each arm and its opposite, nearby roof geometry, fold types and crossing angle.",
        "",
        f"Development selected the {orig['primary']} operating point. A second check compared each proposed change with the existing drawing. Calibration on 64 further surveyed development roofs plus the original development set selected {final['selected']}. At this setting the final check accepts a one-for-one replacement with sufficient optical evidence and preserves an independently supported existing crease. The unrestricted junction model can also trim an arm to form a T. Its extra branches raised false-line counts on independent roofs. [Calibration and evidence](acceptance.json)",
        "",
        f"On independent survey imagery, {probe['examples']} measured three-arm T examples qualified on {probe['roofs']} roofs. The head identified the terminating axis on {probe['learnedCorrectAxis']} and the exact terminating arm on {probe['learnedCorrectArm']}. Choosing the shortest arm gave {probe['shortestCorrectAxis']} correct axes and {probe['shortestCorrectArm']} correct arms. These are controlled junction probes with the crossing location supplied. The drawing metrics below include finding and accepting the actual line.",
        "",
        "## Before and after",
        "",
        "The distance, angle and one-to-one typed overlap rules are identical for all models. Length covered measures marked length within tolerance, including partial overlaps. A full-line match requires at least 90% coverage in both directions. Only one of the six human-edited local roofs is completely labelled. On the other five roofs, unmatched proposals stay unverified unless the edits establish an error. The two small local AI sets have explicit negative strokes. These hits are shown separately.",
        "",
    ]
    for domain, heading in COHORTS.items():
        content.extend(
            [
                "### " + heading,
                "",
                "| Drawing | Misses | Confirmed false | Length covered | Full lines | Unverified lines | Explicit non-fold hits |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for a, label in NAMES.items():
            if a not in scores[domain]:
                continue
            v = scores[domain][a]
            content.append(
                f"| {label} | {v['missed']} / {v['marked']} | {v['confirmedFalse']} | {v['coveredM']:.2f} / {v['markedM']:.2f} m ({100 * v['coveredM'] / v['markedM']:.1f}%) | {v['full']} | {v['unverifiedDrawn']} | {v['markedNonfoldHits']} |"
            )
        content.append("")
    content.extend(
        [
            "The first new 64-roof set exposed the extra branches in the unrestricted version. The second 64-roof set comes from eight other regions and had no drawing scores opened before the final policy was frozen. Across both new sets the final model and earlier Vicmap have identical counts of misses and false lines. The final model covers 1.58 m more. On the older 67-roof survey benchmark the final model loses one match and adds one false line. The weights remain experimental.",
            "",
            "On the 31 focused long marks, covered length changes from "
            + f"{cohort['vicmap']['coveredM']:.2f} m to {cohort['vicmap-checked']['coveredM']:.2f} m of {cohort['vicmap-checked']['markedM']:.2f} m. "
            "The native Fieldwork checks on the two separate ridges and the provisional valley at the same house are tracked independently of the recovered 3.43 m mark. [Scores for individual marks](cohorts.json) · [Per-roof scores](per-roof.csv) · [Cambridge line geometry](cambridge.json)",
            "",
            "## Reproduce the final native drawing",
            "",
            "From the project root, run the following in the roof training environment. It reads the original image and eave and returns the saved model lines in native pixels.",
            "",
            "```sh",
            "python -m scripts.ml.training.check_vicmap_junction_edits predict 37ff5c02f77869d5",
            "```",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(content))


def archive():
    docs = {p.name: p for p in OUT.iterdir() if p.is_file() and p.name != "run.json"}
    for n in (
        "vicmap_junction_sources",
        "fit_vicmap_junction_ends",
        "draw_vicmap_junction_ends",
        "evaluate_vicmap_junction_ends",
        "check_vicmap_junction_edits",
        "fieldwork_vicmap_junction_end",
        "report_vicmap_junction_ends",
    ):
        p = Path(__file__).with_name(n + ".py")
        docs["recipe/" + p.name] = p
    for p in (Path(model.__file__), Path("scripts/ml/tests/test_vicmap_junction_ends.py")):
        docs["recipe/" + p.name] = p
    for name in ("train.jsonl", "calibration.jsonl", "test.jsonl"):
        docs["survey/" + name] = corpus.SURVEY / name
    for group in sources.groups().values():
        for k, r in group:
            if not k.startswith("ch-"):
                p = corpus.WORK / "chips" / (r["id"] + ".png")
                if old.sha(p) != r["chipSha256"]:
                    raise ValueError("Native chip changed")
                docs["vicmap/" + p.name] = p
    hashes = {k: old.sha(p) for k, p in docs.items()}
    data = dict(schema=1, series="vicmap-junction-ends", parent=PARENT.name, files=hashes)
    uid = corpus.digest(encoded(data))[:16]
    data["run"] = uid
    dest = PARENT.parent / uid
    if not dest.is_dir():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            for k, p in docs.items():
                target = stage / k
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
            (stage / "manifest.json").write_bytes(encoded(data))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(data) or any(
        old.sha(dest / k) != h for k, h in hashes.items()
    ):
        raise ValueError("Archive differs from the final drawings")
    corpus.save(OUT / "run.json", data)
    print("Verified", uid, len(hashes), "artifacts", flush=True)


if __name__ == "__main__":
    judge.verify()
    figure()
    report()
    archive()

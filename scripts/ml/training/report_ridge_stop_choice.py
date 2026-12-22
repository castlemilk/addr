"""Render native source comparisons and archive the tested stop selector with its scores."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from PIL import Image

from . import evaluate_ridge_stop_choice as test

old, data, OUT, model = test.old, test.data, test.OUT, test.model


def figure():
    packet = old.read(OUT / "short-ridge.json")
    im = Image.open(packet["source"]["path"]).convert("RGB")
    true = np.array(packet["survey"])
    south = int(np.argmin(packet["before"]["signedBeyondM"]))
    target = true[south]
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 4.1), facecolor="#f8f7f2")
    fig.subplots_adjust(left=0.035, right=0.974, top=0.76, bottom=0.12, wspace=0.08)
    fig.text(
        0.035,
        0.963,
        "The ridge that stopped 1.10 m early",
        fontsize=18,
        va="top",
        weight="bold",
        color="#16352f",
    )
    fig.text(
        0.035,
        0.863,
        "Original 10 cm aerial. The gold cross is the independently surveyed ridge end.",
        fontsize=10,
        color="#29483d",
    )
    x, y = target[0] - 36, target[1] - 43
    w, h = 74, 67
    halo = [patheffects.Stroke(linewidth=3.5, foreground="#24302e"), patheffects.Normal()]
    err = packet["after"]["signedBeyondM"][south]
    status = (
        "Within 1 cm along the ridge"
        if abs(err) < 0.01
        else f"{abs(err):.2f} m " + ("short" if err < 0 else "past the stop")
    )
    for j, ax in enumerate(axes):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(
            ("Original aerial", "Previous model", "New automatic drawing")[j],
            fontsize=12,
            weight="bold",
            color="#16352f",
            loc="left",
            pad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if j == 0:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#ffda63", lw=1.4))
            note = "Box marks the enlarged area"
        else:
            ax.set_xlim(x, x + w)
            ax.set_ylim(y + h, y)
            arm = "before" if j == 1 else "after"
            p = np.array(packet[arm]["points"])
            colour = "#fa8168" if j == 1 else "#5ae5ce"
            ax.plot(*p.T, color=colour, lw=2.3, path_effects=halo)
            ax.plot(*p[south], "o", mfc=colour, mec="#15352c", ms=8)
            ax.plot(*target, "+", ms=15, mew=1.9, color="#ffda63", path_effects=halo)
            note = (
                "1.10 m short along the ridge"
                if j == 1
                else status + " along the ridge"
                if err < -0.01
                else status
            )
        ax.text(0, -0.08, note, transform=ax.transAxes, fontsize=9.5, color="#16352f")
    fig.savefig(OUT / "short-ridge-comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def flagged_figure():
    cases = old.read(OUT / "recheck.json")["trials"]
    recovered = [
        q for q in cases if q["originalCategory"] == "skipped" and q["after"]["errorM"] <= 0.5
    ]
    if not recovered:
        return
    q = max(recovered, key=lambda r: r["before"]["errorM"] - r["after"]["errorM"])
    native = next(row for _, _, row, _ in test.historical()[0] if row["id"] == q["id"])
    drawing = next(
        r for r in old.corpus.records(OUT / "history" / "drawings.jsonl") if r["id"] == q["id"]
    )
    photo = native["image"]["path"]
    with Image.open(photo) as f:
        rgb = f.convert("RGB")
    gt = np.array(q["targetPixels"])
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 4.2), facecolor="#f8f7f2")
    fig.subplots_adjust(left=0.037, right=0.975, top=0.79, bottom=0.13, wspace=0.08)
    fig.text(
        0.037,
        0.95,
        "A previously skipped ridge endpoint",
        weight="bold",
        fontsize=17,
        color="#16352f",
        va="top",
    )
    fig.text(
        0.037,
        0.848,
        "Gold marks the surveyed end. Each overlay highlights the ridge under review.",
        fontsize=10,
        color="#29483d",
    )
    halo = [patheffects.Stroke(linewidth=3.5, foreground="#24302e"), patheffects.Normal()]
    for ax, arm, title in zip(
        axes,
        (None, "before", "after"),
        ("Original aerial", "Previous drawing", "New drawing"),
        strict=True,
    ):
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(title, loc="left", weight="bold", fontsize=12, color="#16352f")
        ax.axis("off")
        if arm:
            line = np.array(drawing[arm][q["outputSlot"]]["points"])
            colour = "#fa8168" if arm == "before" else "#5ae5ce"
            ax.plot(*line.T, color=colour, lw=2, path_effects=halo)
            ax.plot(*line[q["end"]], "o", ms=6, mfc=colour, mec="#24302e")
            ax.plot(*gt, "+", ms=12, mew=1.8, color="#ffda63", path_effects=halo)
            ax.text(
                0,
                -0.06,
                f"{q[arm]['errorM']:.2f} m from the survey point",
                transform=ax.transAxes,
                color="#16352f",
                fontsize=9,
            )
    fig.savefig(OUT / "recovered-endpoint.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def totals():
    records = [old.read(OUT / k / "scores.json") for k in test.NATIVE]
    combined = {a: Counter() for a in ("before", "after")}
    changed = []
    matched = []
    misses = {}
    for k, res in zip(test.NATIVE, records, strict=True):
        for arm in combined:
            combined[arm].update(res["metrics"][k][arm])
        changed.extend(res["movedEnds"])
        matched.extend(res["endpointChanges"])
        misses.update(res["upstreamFailures"])
    return dict(
        roofs=sum(sum(r["counts"].values()) for r in records),
        photosVerified=sum(r["photosVerified"] for r in records),
        metrics=combined,
        moved=len(changed),
        knownAxisMoves=sum(q["onReferenceAxis"] for q in changed),
        newIndependentOvers=sum(q["newOver"] for q in matched),
        newBeyondHalfMOnMovedAxes=sum(r.get("newOver", False) for r in changed),
        upstreamFailures=misses,
    )


def publish():
    for k in ("history", *test.NATIVE):
        test.frozen(k)
    results = totals()
    old.corpus.save(OUT / "combined-scores.json", results)
    figure()
    flagged_figure()
    counts = old.read(OUT / "recheck.json")["summary"]
    t = counts["skipped"]
    p = old.read(OUT / "short-ridge.json")
    end = int(np.argmin(p["before"]["signedBeyondM"]))
    reg = old.read(OUT / "registration.json")
    train = old.read(OUT / "training.json")
    third = old.read(OUT / "independent-registration.json")
    decisions = old.read(OUT / "skipped-decisions.json")
    final_registration = old.read(OUT / "blind-registration.json")
    singles = old.read(OUT / "blind/scores.json")
    held = singles["metrics"]["blind"]
    local = old.read(OUT / "history/scores.json")["metrics"]["mooroolbark"]
    summary = [
        (
            "# Third cohort, rechecked after the bearing fix",
            old.read(OUT / "independent/scores.json")["metrics"]["independent"],
        ),
        (
            "# First 273, rechecked after the hip and parallel fixes",
            old.read(OUT / "fresh/scores.json")["metrics"]["fresh"],
        ),
        (
            "# Next 311, rechecked after the parallel fix",
            old.read(OUT / "confirmation/scores.json")["metrics"]["confirmation"],
        ),
        (f"# Untouched final test, {len(final_registration['ids'])} roofs", held),
        ("# All four groups", results["metrics"]),
        (
            "# Previously tested 902 roofs",
            old.read(OUT / "history/scores.json")["metrics"]["prior-902"],
        ),
        ("# Mooroolbark human edits", local),
    ]
    lines = [
        "# Learning where a roof ridge stops",
        "",
        "The model uses the direction of the eaves and the appearance of both roof faces to place a ridge endpoint. It checks for a physical roof break on both sides of the projected wall. Two hips meeting before that wall can end the ridge earlier. A separate predictor compares nearby parallel strokes over their full length before allowing an extension. If a short move would pull a long ridge sideways, the model checks the eave along the original crest direction.",
        "",
        "The new model is available with `--true-stops` in the local ridge predictor. The previous model remains the default. The larger evaluation still includes unsupported extensions and the challenge set has unresolved endpoints.",
        "",
        "## The 1.10 m short ridge",
        "",
        f"The ridge previously stopped {abs(p['before']['signedBeyondM'][end]):.2f} m short along the surveyed crest. The automatic tip is now within {max(1, round(100 * abs(p['after']['signedBeyondM'][end])))} cm along that crest. The full two-dimensional gap changed from {p['before']['errorM'][end]:.2f} m to {100 * p['after']['errorM'][end]:.1f} cm. The opposite tip is {100 * p['after']['errorM'][1 - end]:.1f} cm from the survey point.",
        "",
        "![Original aerial, previous ridge tip and new automatic tip](short-ridge-comparison.png)",
        "",
        "## The 18 known skipped stops",
        "",
        f"The previous model placed {t['withinHalfM']['before']} of the flagged endpoints within 0.50 m. The new model placed {t['withinHalfM']['after']}. The 18 flags refer to {t['unique']} distinct surveyed tips. Independent one-to-one ridge matching changed from {t['distinctMatchedWithinHalfM']['before']} to {t['distinctMatchedWithinHalfM']['after']} correctly placed tips. The count of flagged tips over 0.50 m past the survey changed from {t['pastHalfM']['before']} to {t['pastHalfM']['after']}. [All 18 decisions](recheck.json)",
        "",
        "The case ledger records the nearest candidate, selected point and reason for each decision. "
        + ", ".join(f"{v} {k}" for k, v in decisions["reasons"].items())
        + f". The local ranking put the surveyed point first in {decisions['stillSkippedLocalWinnerCorrect']} of the cases the final drawing still skipped. [Case ledger](18-skipped-ends.csv)",
        "",
        "![A recovered skipped end on its source aerial](recovered-endpoint.png)"
        if t["withinHalfM"]["after"]
        else "",
        "",
        "## Unaltered aerials",
        "",
        "| Evaluation set | Misses before → after | Confirmed false lines before → after | Marked length covered before → after |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, z in summary:
        a, b = z["before"], z["after"]
        lines.append(
            f"| {name[2:]} | {a['missed']:,} → {b['missed']:,} | {a['confirmedFalse']:,} → {b['confirmedFalse']:,} | {a['coveredM']:,.2f} → {b['coveredM']:,.2f} m |"
        )
    a, b = results["metrics"]["before"], results["metrics"]["after"]
    lines += [
        "",
        f"Across {results['roofs']} roofs, {a['pairedTips']} ends belonged to the same independently matched ridges in both drawings. Ends more than 0.50 m short changed from {a['shortCount']} to {b['shortCount']}. Ends more than 0.50 m past their stop changed from {a['overshootCount']} to {b['overshootCount']}. Of those matched ends, {results['newIndependentOvers']} newly crossed the overrun tolerance. The separate audit of all moved endpoints on identifiable reference axes found {results['newBeyondHalfMOnMovedAxes']} new crossings. Unsupported drawn ridge length changed from {a['unsupportedRidgeM']:,.2f} to {b['unsupportedRidgeM']:,.2f} m.",
        "",
        f"Building IDs, photo hashes and fitting geography were kept separate. Fitting used {train['roofs']} training roofs, including {train['nativeAdditional']} additional crops from the native tiles. The four evaluation groups use Swiss survey geometry and original Swiss aerials. A separate set of {old.read(OUT / 'selection.json')['roofs']} development roofs set the drawing thresholds. Some training controls shorten the drawing on a genuine roof. All test photos use the original tile RGB. The initial {len(reg['fresh']['ids'])} roofs exposed a missed hip junction. The next {len(reg['confirmation']['ids'])} exposed extra length on competing parallel lines. The third group of {len(third['ids'])} roofs came from {len(third['cells'])} additional cells and exposed small sideways changes that rotated longer crests. These three groups are repeat checks. The final {len(final_registration['ids'])} roofs were new buildings and original photo crops from {len(final_registration['cells'])} evaluation-only cells. They were sealed before scoring, after all model settings were fixed. All {results['photosVerified']} evaluation images were checked pixel for pixel against their source TIFF. {len(results['upstreamFailures'])} upstream drawing failures were retained in both arms.",
        "",
        f"On the untouched final test, complete ridges changed from {held['before']['fullRidges']} to {held['after']['fullRidges']}. Ends more than half a metre short changed from {held['before']['shortCount']} to {held['after']['shortCount']}. The original model had {held['before']['overshootCount']} matched ends over half a metre beyond their stop and the new one had {held['after']['overshootCount']}. Newly crossing that tolerance numbered {singles['newOvershoots']}. Unsupported traced ridge length changed from {held['before']['unsupportedRidgeM']:,.2f} m to {held['after']['unsupportedRidgeM']:,.2f} m. Distances quoted to centimetres are model-to-survey differences. The original photography has a 10 cm ground sample distance.",
        "",
        "Misses and false lines count type-specific one-to-one line matches. Covered length also credits correct partial lines. Local human edits are partial and their false-line count includes confirmed errors. The 18 flags and the 1.10 m ridge are historical diagnostic cases outside the fresh totals. [First cohort by roof](fresh/per-roof.csv) · [Second cohort by roof](confirmation/per-roof.csv) · [Third cohort by roof](independent/per-roof.csv) · [Untouched final cohort by roof](blind/per-roof.csv) · [Automatic ridge geometry](short-ridge.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def archive():
    for k in ("history", *test.NATIVE):
        test.frozen(k)
    ml = Path(__file__).resolve().parents[1]
    sha = model.parent.whole.sha
    paths = {
        p.relative_to(OUT).as_posix(): p
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    files = [
        "ridge_stop_choice",
        "ridge_gable_stop",
        "ridge_end_wall",
        "ridge_fragment_stop",
        "ridge_hip_junction",
        "ridge_axis_owner",
        "ridge_stop_bearing",
        "training/learn_ridge_stop_bearing",
        "training/learn_ridge_axis_owner",
        "training/select_ridge_axis_owner",
        "training/review_skipped_stops",
        "training/learn_hip_stop_gate",
        "training/learn_ridge_fragment_stop",
        "training/select_ridge_fragment_stop",
        "training/learn_ridge_end_wall",
        "training/learn_ridge_gable_stop",
        "training/select_ridge_gable_stop",
        "training/calibrate_stop_agreement",
        "predict_natural_crest",
        "tests/test_vicmap_ordered_stops",
        "training/stop_choice_roofs",
        "training/learn_ridge_stop_choice",
        "training/select_ridge_stop_choice",
        "training/evaluate_ridge_stop_choice",
        "training/report_ridge_stop_choice",
    ]
    paths.update({"recipe/" + k + ".py": ml / (k + ".py") for k in files})
    for group in data.SPLITS:
        paths["source-drawings/" + group + ".jsonl"] = data.WORK / (group + "-baseline.jsonl")
    manifest = dict(
        schema=1,
        parent=data.PARENT.name,
        parentManifest=sha(data.PARENT / "manifest.json"),
        series="learned-ridge-stop-choice",
        files={k: sha(v) for k, v in paths.items()},
    )

    def encode(o):
        return (json.dumps(o, sort_keys=True, separators=(",", ":")) + "\n").encode()

    uid = hashlib.sha256(encode(manifest)).hexdigest()[:16]
    manifest["run"] = uid
    dest = data.PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "snapshot"
            stage.mkdir()
            for k, v in paths.items():
                target = stage / k
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(v, target)
            (stage / "manifest.json").write_bytes(encode(manifest))
            stage.rename(dest)
    if (dest / "manifest.json").read_bytes() != encode(manifest) or any(
        sha(dest / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Archived run differs")
    old.corpus.save(
        OUT / "run.json",
        dict(
            run=uid, status="review", manifest=str(dest / "manifest.json"), parent=data.PARENT.name
        ),
    )
    print("Archived", uid, len(paths), "verified files", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("publish", "archive"))
    {"publish": publish, "archive": archive}[p.parse_args().stage]()

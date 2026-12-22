"""Summarise frozen adjoining-roof results and archive the evaluated weights and code."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

from . import evaluate_joined_gables as scoring
from . import report_reciprocal_crests as reciprocal
from . import report_ridge_selection as plots

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

model, data, cases, old, OUT = scoring.model, scoring.data, scoring.cases, scoring.old, scoring.OUT
names = dict(before="Earlier model", single="Retrained, one flight", dual="Retrained, two flights")


def panels(panel):
    return (
        data.records(panel),
        list(old.corpus.records(OUT / panel / "drawings.jsonl")),
        old.read(OUT / panel / "per-pair.json"),
    )


def crop(ax, points, pad):
    p = np.concatenate(points)
    lo, hi = p.min(0) - pad, p.max(0) + pad
    ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))


def illustrate():
    flag = old.read(OUT / "offset/recheck.json")
    fresh = panels("fresh")
    offset = panels("offset")
    focus = next(
        i
        for i, r in enumerate(offset[0])
        if r["source"] == flag["source"] and r["peer"] == flag["peer"]
    )
    # Illustrate the median fresh change in covered length among changed, labelled roofs.
    altered = [
        i
        for i, s in enumerate(fresh[2])
        if s["marks"] and abs(s["dual"]["coveredM"] - s["before"]["coveredM"]) > 0.15
    ]
    if not altered:
        altered = [i for i, s in enumerate(fresh[2]) if s["marks"]]
    order = sorted(
        altered, key=lambda i: fresh[2][i]["dual"]["coveredM"] - fresh[2][i]["before"]["coveredM"]
    )
    fresh_id = order[len(order) // 2]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8), layout="constrained", facecolor="#faf9f5")
    for i, (records, slot) in enumerate(((offset, focus), (fresh, fresh_id))):
        roof, d, s = [v[slot] for v in records]
        raw = cases.image(roof)
        for j, (arm, ax) in enumerate(zip(("survey", "before", "dual"), axes[i], strict=True)):
            plots.layout(ax, raw)
            for key in ("sourceEave", "peerEave"):
                plots.line(ax, roof[key]["ring"], "#e9bb68", ":", 0.85)
            if arm == "survey":
                for mark in s["marks"]:
                    plots.line(ax, mark["near"], "#faf5e4", width=1.8)
                    plots.line(ax, mark["far"], "#2de9c3", width=2.2)
                caption = f"Survey reference  ·  {roof['source'][3:11]}"
            else:
                for k, (link, own) in enumerate(
                    zip(d[arm]["lines"], d[arm]["ownedSource"], strict=True)
                ):
                    plots.line(ax, own, "#faf5e4", width=1.8)
                    plots.line(
                        ax,
                        link["points"],
                        "#ff8a68" if k in s[arm]["falseIndices"] else "#2de9c3",
                        width=2.2,
                    )
                caption = f"{s[arm]['coveredM']:.1f} m covered  ·  {s[arm]['unsupportedM']:.1f} m unsupported"
            crop(ax, [np.array(roof[k]["ring"]) for k in ("sourceEave", "peerEave")], 9)
            ax.text(0.0, -0.012, caption, transform=ax.transAxes, va="top", fontsize=9)
            if i == 0:
                ax.set_title(
                    ("Surveyed crossing", "Earlier model", "Retrained, two flights")[j],
                    loc="left",
                    fontsize=13,
                    weight="bold",
                )
            if j == 0:
                ax.text(
                    0.018,
                    0.97,
                    ("Flagged roof", "Fresh roof")[i],
                    transform=ax.transAxes,
                    va="top",
                    fontsize=9,
                    color="white",
                    bbox=dict(facecolor="#18302a", edgecolor="none", pad=3),
                )
    fig.suptitle(
        "Ridges crossing from one building to the next",
        weight="bold",
        fontsize=17,
        x=0.018,
        ha="left",
    )
    fig.supxlabel(
        "Cream shows the incoming ridge. Green matches the survey on the receiving roof. Orange falls outside the match tolerance.",
        fontsize=9,
    )
    fig.savefig(OUT / "comparison.png", dpi=145, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    old.corpus.save(
        OUT / "illustrated-cases.json",
        dict(
            flagged=flag["source"],
            fresh=fresh[0][fresh_id]["source"],
            freshSelection="Median two-flight change in covered metres among changed labelled pairs",
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9), layout="constrained", facecolor="#faf9f5")
    r = offset[0][focus]
    s = offset[2][focus]
    target = np.array(s["marks"][0]["far"])
    final_paths = old.read(OUT / "reciprocal/flagged-joins.json")["drawings"]
    for j, ax in enumerate(axes):
        exposure = "second" if j == 1 else "primary"
        photo = flag["photographs"][exposure]
        plots.layout(ax, data.second(r) if j == 1 else cases.image(r))
        ax.set_title(
            (str(photo["year"]) + " aerial") if j < 2 else "Survey and model",
            loc="left",
            weight="bold",
            fontsize=12,
        )
        if j < 2:
            ax.scatter(
                *photo["points"], s=62, facecolors="none", edgecolors="#f0be50", linewidths=1.8
            )
        else:
            plots.line(ax, target, "#2de9c3", width=2.4)
            for k, col, st, width in (
                ("after", "#fc805e", "-", 2.6),
                ("before", "#f4d49d", "--", 1.4),
            ):
                for q in final_paths[k]["paths"]:
                    plots.line(ax, q["points"], col, st, width)
        crop(ax, [target], 32)
    fig.suptitle(
        "15F8A3F0  ·  Where the three roof faces meet",
        x=0.012,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="none",
                markeredgecolor="#b88415",
                color="none",
                label="Junction in photograph",
            ),
            Line2D([], [], color="#1aaf94", label="Survey"),
            Line2D([], [], linestyle="--", color="#b7935d", label="Earlier"),
            Line2D([], [], color="#e6754c", label="Two-direction model"),
        ],
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(OUT / "offset/photo-review.png", dpi=155, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def diagnostic_queue():
    rows = old.read(OUT / "review/per-pair.json")
    earlier = {
        (r["source"], r["peer"], r["mark"]): r
        for r in old.read(data.PARENT / "previous/candidate-decisions.json")
    }
    result = []
    for r in rows:
        for m in r["marks"]:
            if not m["focus"]:
                continue
            old_case = earlier[(r["source"], r["peer"], m["mark"])]
            result.append(
                dict(
                    source=r["source"],
                    peer=r["peer"],
                    mark=m["mark"],
                    oldMatchingCandidates=old_case["matchingChoices"],
                    oldBestCorrectScore=old_case["bestCorrectAcceptance"],
                    single=m["single"],
                    dual=m["dual"],
                    singleConnected=m["singleBoth"],
                    dualConnected=m["dualBoth"],
                )
            )
    if len(result) != 23:
        raise ValueError("The historical shortlist changed")
    old.corpus.save(OUT / "review/skipped-ridges.json", result)


def write():
    diagnostic_queue()
    latest = reciprocal.write()
    illustrate()
    reports = {k: old.read(OUT / k / "scores.json") for k in ("review", "offset", "fresh")}
    flag = old.read(OUT / "offset/recheck.json")
    plane = old.read(OUT / "plane-recheck.json")
    ends = old.read(OUT / "hip-ends.json")
    weights = old.read(OUT / "heads.json")
    text = [
        "# Choosing ridges that continue across adjoining roofs",
        "The earlier checkpoint is `09737e01ae2b60d0`. The new model reads both roof outlines, tests the neighbouring roof for a continuing crest, and compares the ends with visible hips and eaves. The one-flight and two-flight predictors were calibrated separately. All three drawings were saved before opening the new survey references.",
        "| Population | Drawing | Missed crossings | False joins | Surveyed length covered | Unsupported length | Matched on both sides | At least 90% complete |\n|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, label in (
        ("fresh", "Fresh"),
        ("review", "First recheck"),
        ("offset", "Second recheck"),
    ):
        r = reports[split]
        for k in scoring.ARMS:
            v = r["totals"][k]
            text[-1] += (
                f"\n| {label}, {r['pairs']} pairs | {names[k]} | {v['misses']} / {v['eligible']} | {v['false']} | {v['coveredM']:.2f} / {v['markedM']:.2f} m ({v['coveredM'] / v['markedM']:.1%}) | {v['unsupportedM']:.2f} m | {v['bothSidesMatched']} | {v['full']} |"
            )
    review = reports["review"]["changes"]
    fresh = reports["fresh"]
    text += [
        f"The untouched set contains {fresh['pairs']} pairs, {fresh['buildings']} different buildings and {fresh['tiles']} test-only Swiss map tiles. Every 10 cm primary image was checked against its archived photograph pixel for pixel. The second flight uses the identical map window. Fitting buildings, image chips and geographical tiles were checked for overlap. These scores measure cross-boundary ridges on Swiss aerials. A Mooroolbark transfer score requires an independently marked set of local adjoining roofs. [Reserved buildings](registration.json) · [Fresh scores](fresh/scores.json) · [Every fresh roof](fresh/per-pair.json)",
        f"The previous model skipped 23 crossings for which it already had a two-sided candidate. On these same 23, the one-flight drawing recovered {review['single']['focusRecovered']} and the two-flight drawing recovered {review['dual']['focusRecovered']}. Of those, {review['single']['focusConnected']} and {review['dual']['focusConnected']} respectively also match on the incoming roof and join at the boundary. [All 23 decisions](review/skipped-ridges.json) · [130-pair recheck](review/scores.json) · [67-pair recheck](offset/scores.json)",
        "Misses and false joins use one-to-one survey matching on the receiving roof with a 0.50 m and 10° tolerance. Length is continuous supported overlap, so a partial line can add metres even when it misses the discrete match. A full line covers at least 90% of both the reference and the prediction. A two-sided match additionally requires an incoming survey match and a connection within 0.65 m.",
        "![Earlier model and two-flight model on the flagged roof and one fresh roof](comparison.png)",
        "## The displaced crossing on 15F8A3F0",
        f"The surveyed receiving ridge is {flag['surveyLengthM']:.2f} m long. The earlier candidate pool had {flag['candidates']['before']['paths']} proposals and {flag['candidates']['before']['both']} matched both arms. The new pool has {flag['candidates']['dual']['paths']:,} proposals. Of these, {flag['candidates']['dual']['both']} qualify as matches on both buildings, and {flag['candidates']['dual']['wholeReceivingAlone']} meet the 90% length rule on the receiving roof. The intersection of those groups contains {flag['candidates']['dual']['wholePeer']} candidates. Only the selected geometry contributes to the scores.",
    ]
    for k in scoring.ARMS:
        q = flag["drawings"][k]
        if q["choices"]:
            p = q["choices"][0]
            short = p["shortByM"]
            desc = f"{abs(short):.2f} m {'short' if short >= 0 else 'past the survey end'}"
            text.append(
                f"{names[k]} drew {p['lengthM']:.2f} m, {np.mean(np.abs(p['sideOffsetM'])):.2f} m laterally from the survey and {desc}. The official score records {q['misses']} miss and {q['false']} false join."
            )
        else:
            text.append(
                f"{names[k]} drew no crossing here. The reference records {q['misses']} miss and {q['false']} false join."
            )
    ph = flag["photographs"]
    text.extend(
        [
            f"A separate image check traced the incoming seam and looked for two diverging hip edges on each original flight. The apparent junction is {ph['primary']['distanceToSurveyTipM']:.2f} m from the survey tip in {ph['primary']['year']} and {ph['second']['distanceToSurveyTipM']:.2f} m away in {ph['second']['year']}. Roof-height displacement, registration and survey simplification remain possible. This measurement is diagnostic. The published scores use the original survey. [Measurements and original sources](offset/recheck.json)",
            "![Original photographs and enlarged tip comparison](offset/photo-review.png)",
            "## St Gallen join",
            f"The independent survey-plane intersection is {plane['surveyLengthM']:.2f} m long. The incoming and receiving crests meet at the same measured height. The official shared-edge reference omitted the receiving crest next to a narrow triangle. The earlier model, one-flight model and two-flight model respectively draw {', '.join(str(plane['drawings'][k]['drawn']) for k in scoring.ARMS)} crossing here. The unchanged scoring rule counts each as false. [Recheck against both planes](plane-recheck.json)",
            "## Training and reproduction",
            f"The image field trained on 357 adjoining training pairs and 878 additional photographed training buildings divided virtually at an exterior-derived boundary. The selection heads trained on {weights['examples']:,} sampled alternatives out of {weights['allChoices']:,} paths from {weights['rows']} further roof pairs. The end-placement model fitted {ends['finiteEnds']:,} local endpoint hypotheses from {ends['usablePairs']} usable pairs across the fitting pools. A separate roof-form model was trained on 1,627 buildings including 395 surveyed flat roofs. The new weights were frozen after validation on 266 pairs for the dual model and 122 for the single model. The photographed chimney continuation and the terrace height step are explicit regression controls. [Selection training](heads.json) · [End training](hip-ends.json) · [Validation](hip-policy.json)",
            "The local predictor accepts `--joined-gables` with an original image and same-frame adjoining footprints. Supply `--second-aerial FILE` for a registered second exposure with the same image dimensions and map window. `--selected-boundary-ridges` replays the earlier checkpoint.",
        ]
    )
    text.insert(1, latest)
    text.insert(2, "## First experiment with one or two aerials")
    confirmation = old.read(OUT / "reciprocal/confirmation/scores.json")
    start, finish = (confirmation["totals"][k] for k in ("before", "after"))
    text.insert(
        1,
        f"**Retain the earlier adjoining-ridge checkpoint.** On {confirmation['pairs']} additional untouched pairs the final selector moved from {start['misses']} to {finish['misses']} misses and from {start['false']} to {finish['false']} false joins. Covered length went from {start['coveredM']:.2f} to {finish['coveredM']:.2f} m. The new weights are available as local experiments. [Independent confirmation](reciprocal/confirmation/scores.json)",
    )
    (OUT / "README.md").write_text("\n\n".join(text) + "\n")


def archive():
    root = Path(model.__file__).parent
    files = {
        str(f.relative_to(OUT)): f for f in OUT.rglob("*") if f.is_file() and f.name != "run.json"
    }
    for p in (
        "joined_gable",
        "joined_gable_field",
        "hipped_crest_path",
        "gable_roof_form",
        "predict_natural_crest",
        "reciprocal_crest",
        "training/reciprocal_crest_roofs",
        "training/learn_reciprocal_crests",
        "training/evaluate_reciprocal_crests",
        "training/report_reciprocal_crests",
        "training/audit_reciprocal_choices",
        "tests/test_reciprocal_crests",
        "training/joined_gable_roofs",
        "training/learn_joined_gables",
        "training/learn_joined_gable_field",
        "training/learn_gable_roof_form",
        "training/learn_gable_rivals",
        "training/learn_hipped_crest_ends",
        "training/calibrate_joined_gables",
        "training/calibrate_hipped_crest_ends",
        "training/evaluate_joined_gables",
        "training/check_joined_crest_photos",
        "training/report_joined_gables",
        "tests/test_joined_gables",
    ):
        files["recipe/" + p + ".py"] = root / (p + ".py")
    manifest = dict(
        schema=1,
        series="physical-ridge-continuation",
        parent=data.PARENT.name,
        parentManifest=data.sha(data.PARENT / "manifest.json"),
        files={k: data.sha(v) for k, v in files.items()},
    )

    def encode(v):
        return (json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode()

    key = hashlib.sha256(encode(manifest)).hexdigest()[:16]
    manifest["run"] = key
    dest = data.PARENT.parent / key
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp) / "snapshot"
            for name, path in files.items():
                output = stage / name
                output.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, output)
            (stage / "manifest.json").write_bytes(encode(manifest))
            if not dest.exists():
                stage.rename(dest)
    if (dest / "manifest.json").read_bytes() != encode(manifest) or any(
        data.sha(dest / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Changed archived recipe or drawing")
    old.corpus.save(
        OUT / "run.json",
        dict(
            id=key,
            parent=data.PARENT.name,
            manifest=str(dest / "manifest.json"),
            status="local-evaluation",
        ),
    )
    print("Verified local evaluation", key, flush=True)


if __name__ == "__main__":
    write()
    archive()

"""Publish checked examples, remaining candidate gaps and release results for the frozen weights."""

from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from .. import roof_valley_weights as model
from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import edit_valley_weights as edit
from . import evaluate_fold_junctions as bench
from . import reserve_weight_roofs as fresh
from . import score_valley_weights as score
from .prepare_parallel_folds import compressed, saved

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

GROUPS = (
    ("fresh", "New Christchurch roofs"),
    ("replay96", "Earlier Christchurch roofs"),
    ("signedMooroolbark", "Mooroolbark human edits"),
)
EXAMPLES = (
    ("2037522", "automatic", "Christchurch 2037522", "Laser confirms 3.25 m of the new valley"),
    ("0ead4a2d63f58042", "review", "24 Cambridge Road", "The longer line follows the human edit"),
    (
        "1957307",
        "automatic",
        "Christchurch 1957307",
        "The longer line follows a shadow at the gable ends",
    ),
)


def drawing(ctx, changes, tier):
    rows = {r["id"]: r for r in ctx["tiers"][tier]["lines"]}
    for e in changes:
        a, b = e["before"], e["after"]
        if a is not None and a != rows[a["id"]]:
            raise ValueError("Change does not match the baseline")
        if b is None:
            del rows[a["id"]]
        else:
            rows[b["id"]] = b
    return list(rows.values())


def matches(truth, predicted, g):
    return bench.scoring.line_match_pairs(
        (np.asarray(truth) * g).tolist(), (np.asarray(predicted) * g).tolist()
    )


def diagnostics(rows):
    remaining = []
    duplicate = defaultdict(lambda: {tier: Counter() for tier in score.TIERS})
    for row in rows:
        split, uid = row["split"], row["id"]
        ctx, data = score.read_case(edit.output(split, uid))
        truth, g = ctx["refs"]["valley"], ctx["g"]
        for tier in score.TIERS:
            before = ctx["tiers"][tier]["lines"]
            after = drawing(ctx, row[tier]["edits"], tier)
            if split in ("test", "replay"):
                assert (
                    score.drawing_hash(after) == score.sealed()[split][uid]["editedWeights"][tier]
                )
            for name, layer in (("before", before), ("after", after)):
                pred = [r["points"] for r in layer if r["kind"] == "valley"]
                pairs = matches(truth, pred, g)
                matched = {j for _, j in pairs}
                duplicate[split][tier][name] += sum(
                    bool(matches(truth, [p], g)) for j, p in enumerate(pred) if j not in matched
                )
            if split == "human" and tier == "review":
                found = {i for i, _ in pairs}
                for i, ref in enumerate(truth):
                    if i in found:
                        continue
                    options = [j for j, p in enumerate(data["p"]) if matches([ref], [p], g)]
                    raw = any(matches([ref], [p], g) for p in data["raw"])
                    remaining.append(
                        dict(
                            address=ctx["address"],
                            object=uid,
                            reference=i,
                            signed=ctx["signed"],
                            matchedPhotoCandidate=bool(options),
                            matchedBeforeLanding=raw,
                        )
                    )
    return dict(missedHumanValleys=remaining, duplicateValleyClaims=duplicate)


def intervals(rows):
    # Resample whole imagery areas so that neighbouring roofs move together.
    out = {}
    for split in ("test", "replay"):
        blocks = defaultdict(lambda: np.zeros(3))
        for r in rows:
            if r["split"] != split:
                continue
            a, b = (r["automatic"][k]["valley"] for k in ("baseline", "editedWeights"))
            blocks[r["area"]] += (
                a["reference"],
                b["matched"] - a["matched"],
                b["false"] - a["false"],
            )
        v = np.array(list(blocks.values()))
        rng = np.random.default_rng(24)
        draws = v[rng.integers(len(v), size=(10000, len(v)))].sum(1)
        valid = draws[:, 0] > 0
        out[split] = dict(
            recallPointChange95=np.percentile(100 * draws[valid, 1] / draws[valid, 0], [2.5, 97.5])
            .round(2)
            .tolist()
        )
    return out


def gate(sets):
    result = dict(automatic=True, review=True)
    checks = {}
    for group, _ in GROUPS:
        checks[group] = {}
        for tier in score.TIERS:
            r = sets[group][tier]
            a, b = r["baseline"], r["editedWeights"]
            gain = b["valley"]["matched"] - a["valley"]["matched"]
            wrong = sum(b[k]["false"] - a[k]["false"] for k in bench.cases.KINDS)
            stable = all(
                b[k]["matched"] >= a[k]["matched"]
                and b[k]["continuousM"] >= a[k]["continuousM"] - 0.01
                for k in bench.cases.KINDS
            )
            if group == "signedMooroolbark":
                ok = stable and wrong <= 0 and not r["newCloseRidgePairs"]
            elif tier == "automatic":
                ok = stable and gain > 0 and wrong <= 0 and not r["newCloseRidgePairs"]
            else:
                ok = (
                    b["valley"]["continuousM"] > a["valley"]["continuousM"]
                    and gain > 0
                    and 3 * wrong <= gain
                    and not r["newCloseRidgePairs"]
                )
            checks[group][tier] = dict(passed=ok, gainedValleys=gain, extraConfirmedFalse=wrong)
            result[tier] &= ok
    return dict(promote=result, panels=checks)


def figure(rows):
    by_id = {r["id"]: r for r in rows}
    local = {o["id"]: photo for _, _, o, _, _, photo in human_cases(Path("data"))}
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.65))
    fig.set_facecolor("#f8f8f5")
    fig.subplots_adjust(left=0.032, right=0.968, top=0.884, bottom=0.098, hspace=0.38, wspace=0.055)
    fig.text(
        0.033,
        0.963,
        "Where the valley weights changed a drawing",
        fontsize=17,
        weight="bold",
        color="#17352d",
    )
    fig.text(
        0.034,
        0.934,
        "Two measured gains and one false extension on the original aerials",
        fontsize=11,
        color="#405750",
    )
    gold, cyan = "#ffd35a", "#67f7f3"
    for i, (uid, tier, title, subtitle) in enumerate(EXAMPLES):
        row = by_id[uid]
        ctx, _ = score.read_case(edit.output(row["split"], uid))
        (e,) = row[tier]["edits"]
        g = ctx["g"]
        if uid in local:
            im = orig = local[uid]
        else:
            im, _, _, _, orig = fresh.inputs(uid, original=True)
        geom = np.array(e["after"]["points"]) * g
        centre = geom.mean(0)
        radii = np.maximum(np.ptp(geom, axis=0) * 0.65, [2.5, 2.0])
        h = max(radii[1] + 1.0, (radii[0] + 1.45) / 1.55)
        surveyed = [
            np.asarray(k) * g
            for k in ctx["refs"]["valley"]
            if matches([k], [e["after"]["points"]], g)
        ]
        for j, ax in enumerate(axes[i]):
            ax.imshow(
                orig,
                extent=(-g / 2, (im.width - 0.5) * g, (im.height - 0.5) * g, -g / 2),
                interpolation="nearest",
            )
            ax.set(
                xlim=(centre[0] - 1.55 * h, centre[0] + 1.55 * h),
                ylim=(centre[1] + h, centre[1] - h),
            )
            ax.axis("off")
            if i == 0:
                ax.set_title(
                    ("Original aerial", "Earlier model", "Edited weights")[j],
                    fontsize=12,
                    loc="left",
                    pad=7,
                )
            if j:
                item = e["before" if j == 1 else "after"]
                if item is not None:
                    p = np.array(item["points"]) * g
                    ax.plot(
                        *p.T,
                        color=gold,
                        lw=2.3,
                        path_effects=[Stroke(linewidth=3.7, foreground="#25332f"), Normal()],
                    )
                for p in surveyed:
                    ax.plot(
                        *p.T,
                        color=cyan,
                        lw=1.4,
                        ls=(0, (2, 2)),
                        path_effects=[Stroke(linewidth=2.4, foreground="#224b48"), Normal()],
                    )
            if j == 0:
                ax.text(
                    0.02,
                    0.96,
                    title,
                    transform=ax.transAxes,
                    va="top",
                    fontsize=9,
                    color="white",
                    bbox=dict(facecolor="#132c28", edgecolor="none", alpha=0.90, pad=3),
                )
                x0, y0 = centre[0] - 1.35 * h, centre[1] + 0.79 * h
                ax.plot(
                    [x0, x0 + 2],
                    [y0, y0],
                    color="white",
                    lw=2,
                    path_effects=[Stroke(linewidth=3.3, foreground="#33423c"), Normal()],
                )
                ax.annotate(
                    "2 m",
                    (x0 + 1, y0),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color="white",
                    path_effects=[Stroke(linewidth=2, foreground="#213630"), Normal()],
                )
        axes[i, 0].text(
            0,
            -0.11,
            subtitle,
            transform=axes[i, 0].transAxes,
            fontsize=9.5,
            color="#263e35",
            va="top",
        )
    fig.legend(
        [Line2D([], [], color="#a87c00", lw=3), Line2D([], [], color="#147b79", lw=2, ls="--")],
        ["Model valley", "Matched reference from laser or human edit"],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.028, 0.008),
        frameon=False,
        fontsize=9,
    )
    fig.savefig(edit.REPORT / "comparison.jpg", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def metric_row(name, panel):
    a, b = (panel[v]["valley"] for v in ("baseline", "editedWeights"))

    def pair(k, digits=0):
        return f"{a[k]:.{digits}f} → {b[k]:.{digits}f}"

    return f"| {name} | {a['reference']} | {pair('matched')} | {pair('missed')} | {pair('false')} | {pair('unsupported')} | {pair('continuousM', 2)} |"


def main():
    result = bench.read(edit.REPORT / "scores.json")
    sets = result["sets"]
    ledger = edit.REPORT / "per-roof.json.gz"
    if result["ledger"] != model.file_hash(ledger):
        raise ValueError("Changed benchmark")
    rows = saved(ledger)
    extra = bench.read(edit.REPORT / "photo-replay.json")
    if extra["model"] != result["model"]:
        raise ValueError("The aerial replay used different weights")
    fit, selected = bench.read(edit.FIT), bench.read(edit.CHOSEN)
    card, _ = model.release_weights(model.REGISTRATION)
    if card["fit"] != model.file_hash(edit.FIT) or card["calibration"] != model.file_hash(
        edit.CHOSEN
    ):
        raise ValueError("The training or calibration file changed")
    compressed(edit.REPORT / "training-and-validation.json.gz", dict(fit=fit, selection=selected))
    audit = diagnostics(rows)
    audit.update(areaBootstrap=intervals(rows), release=gate(sets))
    atomic_json(edit.REPORT / "audit.json", audit)
    figure(rows)
    table = "| Panel | Reference valleys | Matched | Missed | Confirmed false | Unresolved | Covered length (m) |\n|---|---:|---:|---:|---:|---:|---:|"
    tables = {
        tier: "\n".join(
            [
                table,
                *(metric_row(f"{n} ({sets[k]['roofs']})", sets[k][tier]) for k, n in GROUPS),
                *(
                    metric_row(f"{n} aerial-only replay ({s['roofs']})", s[tier])
                    for n, s in extra["groups"].items()
                ),
            ]
        )
        for tier in score.TIERS
    }
    missed = audit["missedHumanValleys"]
    visible = sum(r["matchedPhotoCandidate"] for r in missed)
    repeats = audit["duplicateValleyClaims"]
    ci = audit["areaBootstrap"]["test"]["recallPointChange95"]
    (edit.REPORT / "README.md").write_text(f"""# Learned valley weights

The stricter automatic drawing recovered six valleys on 96 new Christchurch roofs and seven on the earlier 96. The earlier panel added two confirmed false valleys. Both automatic and expanded-review drawings are available for comparison. The new weights are opt-in.

![Examples on the original aerials](comparison.jpg)

## Automatic drawings

{tables["automatic"]}

On the new roofs, valley recall rose from 40.4% to 51.9%. A paired bootstrap across 66 imagery areas puts the change between {ci[0]:.1f} and {ci[1]:.1f} percentage points at 95%. Individual areas vary. The earlier 96 cover 58 areas. Ridge and hip matches held on both panels. Both added zero close ridge pairs. Extra valleys claiming an already-matched reference stayed at {repeats["test"]["automatic"]["after"]} on the fresh panel and {repeats["replay"]["automatic"]["after"]} on the earlier panel.

## Expanded review drawings

{tables["review"]}

Five of the six Mooroolbark human edits are partial. Unresolved lines have insufficient independent evidence. A match requires the right type, compatible direction and at least half of each line in a shared 0.5 m corridor. Covered length credits each similarly oriented reference metre once, including partial matches. The Christchurch reference set consists of photographed seams verified against a separate laser flight. The supplementary aerial-only comparison uses a fixed one-in-five building sample across all four Bern and seven Christchurch historical test tiles. Those roofs were excluded from fitting and calibration.

## What changed inside the model

Version 24 directly refits all 32 coefficients and the bias of the existing valley output. The fitted correction also uses 67 aerial and roof-shape features, including a second image encoder, and 16 earlier-flight height features. The original feature extractor and the two competing output columns are fixed. The fit used {len(fit["ids"]):,} roofs and {fit["photoKnown"] + fit["heightKnown"]:,} labelled seam observations, including {fit["photoValleys"] + fit["heightValleys"]} positives. Cutoffs were chosen on 322 separate aerial-only roofs and 72 roofs with earlier heights. The six local human edits were withheld throughout.

On the fresh survey panel, average precision for ranking the 827 independently classified candidate segments was 0.539 with the original weights, 0.586 with the edited aerial weights and 0.737 with aerial and earlier-flight weights together. On the earlier panel the corresponding results were 0.404, 0.444 and 0.683. Restoring only the original 32 valley coefficients and bias while retaining every other new weight reduced fresh average precision from 0.737 to 0.711. In expanded review this produced one more true match and eleven more confirmed false valleys. These ranking scores describe candidate selection. The drawing tables measure final geometry.

The model can extend a free endpoint along a visible crease, withdraw an isolated weak valley or add a surveyed branch. It preserves connected vertices. Aerial-only validation supported withdrawing some weak valleys and extending some ends. Adding new branches met the validation criteria only when earlier survey evidence was available. Both survey panels had frozen drawings before the independent flight was used to score them. On roof 2037522, the reference supports 3.25 m of the 3.83 m valley. The outer 0.59 m needs a separate endpoint check.

## Remaining failures

Of the {len(missed)} missed human-marked valleys in the Mooroolbark review drawings, {visible} had an image candidate matching the signed line and {len(missed) - visible} had no matching candidate after endpoint placement. These are separate training needs. Learn to select the former from aerial evidence and generate more complete photographed branches for the latter. At 24 Cambridge Road the longer photographed branch adds 0.94 m of agreement with the signed line.

On roof 1957307 two offset gabled sections meet end to end. Both models followed a cast shadow beside their shared edge. The independent laser survey classifies the longer diagonal as planar. [Corrected drawing and measurements from both flights](../gable-abutments/README.md)

On the aerial-only Christchurch replay, suppressing a short line on roof 1970689 lost a verified valley. Independent support before withdrawing a short branch remains important. The fresh expanded tier added three confirmed false valleys for seven recoveries. The earlier expanded tier added six for ten. Both exceed the preset limit of one extra false per three recoveries.

## Reproduce and inspect

Run `task property:roof-network:evaluate-valley-weights` for the full comparison. `task property:roof-network:trace-height-ridges CLI_ARGS="2037522 --version v24"` runs the new model on the case in the first row. Select **Learned valleys (v24)** in Scenes for the aerial-only version. [Open 24 Cambridge Road in review](http://127.0.0.1:3008/scenes?scene=house-30296&status=all&frame=all&lots=all&object=0ead4a2d63f58042&layer=model&valleys=weighted&crestReview=1)

The full source fingerprints, distributions and training decisions are available alongside the drawings. [Trained weights and model card](../../../scripts/ml/data/fold-model/learned-valley-weights-v24.json) · [Training and validation records](training-and-validation.json.gz) · [Scores and weight comparisons](scores.json) · [Per-roof edits](per-roof.json.gz) · [Blind prediction hashes](sealed-drawings.json) · [Aerial-only comparison](photo-replay.json) · [Local remaining misses and release decision](audit.json)

Christchurch imagery and heights © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. The 2020–21 returns are available to inference. The 2024–25 returns verify the drawings. [2025 aerials](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [Earlier laser flight](https://data.linz.govt.nz/layer/d3W4HggwsqdVL7R/canterbury-christchurch-lidar-point-cloud-2020-2021/) · [Independent laser flight](https://data.linz.govt.nz/layer/d3Wpd6gJGx22xgb/canterbury-christchurch-lidar-point-cloud-2024-2025/)

Bern roof geometry is from the Swiss Federal Office of Topography. The Mooroolbark aerial and signed marks come from the frozen local scene records. [swissBUILDINGS3D](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta)
""")


if __name__ == "__main__":
    main()

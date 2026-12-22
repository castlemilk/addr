"""Draw the full gabled roof and its junction using the same source pixels in every panel."""

import matplotlib
import numpy as np

from . import evaluate_gable_abutments as replay
from .prepare_parallel_folds import saved

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

COLOURS = dict(ridge="#61ebce", hip="#e4c6ff", valley="#ff815e", join="#ffffff")
PHOTO = "https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/"
EARLIER = "https://data.linz.govt.nz/layer/d3W4HggwsqdVL7R/canterbury-christchurch-lidar-point-cloud-2020-2021/"
LATER = "https://data.linz.govt.nz/layer/d3Wpd6gJGx22xgb/canterbury-christchurch-lidar-point-cloud-2024-2025/"


def stroke(ax, points, kind):
    width = {"valley": 2.2, "join": 2.1, "ridge": 1.65, "hip": 1.05}[kind]
    ax.plot(
        *np.asarray(points).T,
        color=COLOURS[kind],
        lw=width,
        ls=(0, (1, 2)) if kind == "join" else "-",
        dash_capstyle="round",
        solid_capstyle="round",
        path_effects=[Stroke(linewidth=width + 1.15, foreground="#20302e"), Normal()],
    )


def figure(case):
    photo, roof, g, _, original = replay.source.inputs(case["id"], original=True)
    versions = ("v23", "v24", "v23.1")
    graphs = {v: replay.trace(case["id"], v) for v in versions}
    (join,) = case["automatic"]["v23.1Joins"]
    if (
        graphs["v23.1"]["gableAbutments"] != [join]
        or graphs["v23.1"]["gableEndEdits"] != case["automatic"]["v23.1Ends"]
        or any(
            sum(r["kind"] == kind for r in graph["lines"]) != case["automatic"][v][kind]["drawn"]
            for v, graph in graphs.items()
            for kind in ("ridge", "hip", "valley")
        )
    ):
        raise ValueError("Rendered drawing differs from the scored case")

    extent = (-0.5, photo.width - 0.5, photo.height - 0.5, -0.5)
    west, north, east, south = roof.bounds
    full = (west - 9, east + 9, south + 6, north - 6)
    cx, cy = np.mean(join["visibleJoinPoints"], axis=0)
    detail = (cx - 3.65 / g, cx + 3.65 / g, cy + 1.85 / g, cy - 1.85 / g)
    fig, axes = plt.subplots(2, 4, figsize=(11.3, 6.45), gridspec_kw=dict(height_ratios=[2.6, 1]))
    fig.patch.set_facecolor("#f6f6f2")
    fig.subplots_adjust(
        left=0.029, right=0.971, top=0.814, bottom=0.114, wspace=0.047, hspace=0.075
    )
    fig.text(
        0.03, 0.946, "Where the two gabled roofs meet", fontsize=19, weight="bold", color="#17332c"
    )
    fig.text(
        0.03,
        0.907,
        "Christchurch 1957307  ·  Original 7.5 cm aerial and automatic model drawings",
        fontsize=10.7,
        color="#435850",
    )
    metres = case["feedback"]["tracedLengthM"]
    titles = ("Original aerial", "Earlier model · v23", "Edited weights · v24", "Corrected · v23.1")
    captions = (
        "Original junction detail",
        *(f"{metres[v]:.2f} m of false valley" for v in versions[:2]),
        "Gable junction · 0 m of valley",
    )
    for col, (title, caption, version) in enumerate(
        zip(titles, captions, (None, *versions), strict=True)
    ):
        graph = graphs.get(version)
        for row, window in enumerate((full, detail)):
            ax = axes[row, col]
            ax.imshow(original, extent=extent, interpolation="nearest", aspect="equal")
            ax.set(xlim=window[:2], ylim=window[2:])
            ax.axis("off")
            if graph:
                for kind in ("hip", "ridge", "valley"):
                    for line in graph["lines"]:
                        if line["kind"] == kind:
                            stroke(ax, line["points"], kind)
                for item in graph.get("gableAbutments", []):
                    stroke(ax, item["visibleJoinPoints"], "join")
            if row == 0:
                ax.set_title(title, loc="left", pad=8, weight="bold", fontsize=11, color="#233a33")
            else:
                ax.text(
                    0,
                    -0.09,
                    caption,
                    transform=ax.transAxes,
                    va="top",
                    fontsize=8.7,
                    color="#2f463d",
                )
            if row == 1 and col == 0:
                x, y = window[0] + 1.6, window[2] - 1.6
                ax.plot([x, x + 1 / g], [y, y], color="white", lw=2.0)
                ax.annotate(
                    "1 m",
                    (x + 0.5 / g, y),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    color="white",
                    fontsize=7,
                    path_effects=[Stroke(linewidth=1.9, foreground="#213630"), Normal()],
                )
    fig.legend(
        [
            Line2D([], [], color=c, lw=w, ls=ls)
            for c, w, ls in (
                ("#167768", 2.2, "-"),
                ("#79599d", 1.7, "-"),
                ("#c44e30", 2.4, "-"),
                ("#414c48", 2.2, ":"),
            )
        ],
        ["Ridge", "False hip", "False valley", "Visible gable junction"],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.022, 0.003),
        frameon=False,
        fontsize=9.5,
    )
    fig.savefig(replay.OUT / "1957307-comparison.jpg", dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    out = replay.OUT
    scores = replay.bench.read(out / "results.json")
    case = replay.bench.read(out / "case.json")
    ledger = out / "per-roof.json.gz"
    if (
        replay.model.weighted.file_hash(ledger) != scores["ledger"]
        or replay.model.weighted.file_hash(replay.model.REGISTRATION) != scores["model"]
        or case
        != next(r for r in saved(ledger) if r["id"] == replay.CASE and r["group"] == "chc96v24")
    ):
        raise ValueError("The model or measurements differ from the scored drawings")
    figure(case)
    feedback = case["feedback"]
    length = feedback["tracedLengthM"]
    (end,) = case["automatic"]["v23.1Ends"]
    before_m = float(np.linalg.norm(np.diff(end["ridgeBefore"]["points"], axis=0)) * feedback["g"])
    after_m = float(np.linalg.norm(np.diff(end["ridgeAfter"]["points"], axis=0)) * feedback["g"])
    if feedback["independentHipLabels"] != [0, 0]:
        raise ValueError("Both removed hip proposals require independent confirmation")
    tiers = scores["sets"]["chc96v24"]["automatic"]
    rows = []
    for label, version in (
        ("Earlier", "v23"),
        ("Earlier with gable check", "v23.1"),
        ("Edited weights", "v24"),
        ("Edited weights with gable check", "v24.1"),
    ):
        valley = tiers[version]["valley"]
        rows.append(
            f"| {label} ({version}) | {length[version]:.2f} m | {valley['missed']} | {valley['false']} | {valley['unsupported']} | {valley['continuousM']:.2f} m |"
        )
    total = sum(s["roofs"] for s in scores["sets"].values())
    if any(x for tiers in scores["otherChanged"].values() for x in tiers.values()):
        raise ValueError("Another roof changed. Reassess the published interpretation.")
    (out / "README.md").write_text(f"""# Two abutting gabled roofs at Christchurch 1957307

Both roof sections have their own ridge. Their ends meet with a sideways offset of {feedback["crestSpacingM"]:.2f} m. The diagonal at the join follows the edge of a cast shadow. The earlier model traced {length["v23"]:.2f} m of it as a valley and the edited weights extended it to {length["v24"]:.2f} m. Both corrected models keep the two ridges and draw the visible portion of the shared edge as a gable junction.

![Full original aerial, both earlier drawings and the corrected drawing, with enlarged views of the junction](1957307-comparison.jpg)

The 2020–21 laser flight measured a step at three places along the join. The independent 2024–25 flight measured steps of {abs(feedback["independentFlight"]["stepsM"][0]):.2f} m and {abs(feedback["independentFlight"]["stepsM"][1]):.2f} m in opposite directions as the two pitched surfaces passed one another.

At the north end, the models had drawn two hips and cut the ridge short under the tree shadow. Both flights show a single sloping plane across each purple line and a crest continuing between them. The corrected automatic drawing removes both false hips, extends the northern ridge from {before_m:.2f} m to {after_m:.2f} m, and moves its endpoint to the photographed roof edge. The earlier flight supported the extension at {end["survey"]["supportedStations"]} sampling positions. The later flight independently supports the same endpoint.

## Automatic valley results on the 96 Christchurch roofs containing this case

| Model | False valley drawn at this join | Missed valleys | Confirmed false | Unresolved | Reference length covered |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The user's correction applies to the diagonal on this roof. In the original independent scoring, the shorter line was unresolved and the extended line was confirmed false. Across the same panel, confirmed false hips fell from {tiers["v23"]["hip"]["false"]} to {tiers["v23.1"]["hip"]["false"]} with the earlier model. Missed hips stayed at {tiers["v23.1"]["hip"]["missed"]}.

Across {total} roofs, this was the only changed drawing at either confidence level for either model. The other {scores["otherRoofs"]} include the six Mooroolbark roofs with human edits, two Christchurch survey panels and aerial-only examples from Bern and Christchurch. The flagged case informed the change. Another independently labelled abutment is needed to measure how often this check finds them. [Per-roof results](per-roof.json.gz) · [Panel totals](results.json) · [Case measurements](case.json)

The check compares offset ridge ends, the transverse roof edge and the dark band beside it. In survey mode it also requires a repeated height step and checks for a drainage trough. An aerial-only junction is marked for review. The registered Christchurch tracer uses the earlier weights with this check where the native photo and earlier survey are available. The corrected weighted version is available as `v24.1`. The original `v23` and `v24` drawings remain reproducible.

Run `task property:roof-network:evaluate-gable-junctions` to reproduce the comparison. Run `task property:roof-network:trace-height-ridges CLI_ARGS=1957307` for the default drawing.

Imagery and laser data © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. [Original aerial]({PHOTO}) · [2020–21 flight]({EARLIER}) · [Independent 2024–25 flight]({LATER})
""")


if __name__ == "__main__":
    main()

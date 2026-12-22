"""Display the two sealed automatic predictions and the independent survey on the same aerial."""

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from .check_colour_edge_junctions import OUT, parent
from .small_eave_returns import digest, read


def plot():
    matplotlib.use("Agg")
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    audit = read(OUT / "branch-audit.json")["pictured"]
    earlier = read(OUT.parent / "wing-junction-choice" / "junction-audit.json")["pictured"]
    if earlier["id"] != audit["id"] or earlier["survey"]["points"] != audit["survey"]["points"]:
        raise ValueError("The original photographic proposal belongs to a different survey branch")
    row = next(r for r in parent.eaves.parent.population() if r["id"] == audit["id"])
    src = Path(row["image"]["path"])
    if digest(src) != row["image"]["sha256"]:
        raise ValueError("The frozen original has changed")
    with Image.open(src) as f:
        aerial = np.array(f.convert("RGB"))
    survey = np.asarray(audit["survey"]["points"])
    centre = survey.mean(0)
    zoom = max(3.7 / row["metresPerPixel"], 0.78 * np.ptp(survey, axis=0).max())
    ink = "#203639"
    blue = "#21dbea"
    yellow = "#ffd355"
    orange = "#ff965f"
    fig, ax = plt.subplots(1, 4, figsize=(12.3, 4.32))
    fig.patch.set_facecolor("#f7f6ee")
    fig.subplots_adjust(left=0.022, right=0.982, bottom=0.218, top=0.76, wspace=0.06)
    for i, (axis, title) in enumerate(
        zip(
            ax,
            [
                "Original aerial",
                "Previous drawing",
                "New automatic drawing",
                "Colour fit for review",
            ],
            strict=True,
        )
    ):
        axis.imshow(aerial, interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        mid, rad = centre, zoom
        if i == 0:
            eave = np.array(row["eave"]["ring"])
            mid = (eave.min(0) + eave.max(0)) / 2
            rad = 0.56 * np.ptp(eave, axis=0).max()
            axis.add_patch(
                Rectangle(centre - zoom, 2 * zoom, 2 * zoom, fill=False, edgecolor=yellow, lw=1.7)
            )
            caption = f"Surveyed span  {audit['survey']['lengthM']:.2f} m"
        else:
            detail = earlier["photoFit"] if i == 3 else audit[("before", "after")[i - 1]]
            line_colour = orange if i == 3 else blue
            if detail:
                line = np.asarray(detail["points"])
                axis.plot(
                    *line.T,
                    color=line_colour,
                    linewidth=2.8,
                    solid_capstyle="round",
                    path_effects=[effects.withStroke(linewidth=4.1, foreground=ink)],
                )
                axis.scatter(*line.T, s=33, facecolor=line_colour, edgecolor=ink, lw=0.8, zorder=3)
                caption = f"{detail['lengthM']:.2f} m  ·  {detail['angleErrorDeg']:.2f}° off survey"
            else:
                caption = "Surveyed valley missed"
            axis.plot(
                *survey.T,
                color=yellow,
                linewidth=1.8,
                linestyle=(0, (3, 2)),
                zorder=4,
                path_effects=[effects.withStroke(linewidth=3, foreground=ink)],
            )
            axis.scatter(
                *survey.T, s=30, marker="D", facecolor=yellow, edgecolor=ink, lw=0.7, zorder=5
            )
        axis.set_xlim(mid[0] - rad, mid[0] + rad)
        axis.set_ylim(mid[1] + rad, mid[1] - rad)
        axis.set_title(title, loc="left", size=12, weight="semibold", color=ink, pad=7)
        axis.set_xlabel(caption, loc="left", size=9, color=ink, labelpad=6)
    fig.suptitle(
        "Both junctions on the pictured Swiss valley",
        x=0.023,
        y=0.94,
        ha="left",
        color=ink,
        size=18,
        weight="semibold",
    )
    fig.legend(
        [
            Line2D([0], [0], color=yellow, marker="D", ls="--"),
            Line2D([0], [0], color=blue, marker="o"),
            Line2D([0], [0], color=orange, marker="o"),
        ],
        ["Independent survey", "Automatic drawing", "Photographic alternative for review"],
        loc="lower left",
        bbox_to_anchor=(0.015, 0.024),
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "pictured-valley.png", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    plot()

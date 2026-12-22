"""Plot the actual two drawings, survey and (if needed) withheld alternative on identical pixels."""

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from . import check_wing_junction_choice as check
from .small_eave_returns import digest, read


def run():
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    report = read(check.OUT / "junction-audit.json")
    focus = report["pictured"]
    row = next(r for r in check.previous.eaves.parent.population() if r["id"] == focus["id"])
    native = Path(row["image"]["path"])
    if digest(native) != row["image"]["sha256"]:
        raise ValueError("Photograph changed")
    with Image.open(native) as im:
        rgb = np.asarray(im.convert("RGB"))
    g = row["metresPerPixel"]
    ref = np.asarray(focus["survey"]["points"])
    centre = ref.mean(0)
    extent = max(4 / g, np.ptp(ref, axis=0).max() * 0.75)
    gold = "#ffd054"
    blue = "#55d8f7"
    ink = "#132d30"
    panels = [
        ("Whole roof", None),
        ("Survey", None),
        ("Earlier drawing", focus["before"]),
        ("New drawing", focus["after"]),
    ]
    fitted = focus.get("photoFit")
    if fitted and (
        focus["after"] is None
        or not np.allclose(focus["after"]["points"], fitted["points"], atol=0.01)
    ):
        panels.append(("Colour edge fit", fitted))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.03 * len(panels), 3.9))
    fig.patch.set_facecolor("#f7f6ef")
    fig.subplots_adjust(left=0.022, right=0.989, bottom=0.23, top=0.76, wspace=0.065)

    def stroke(ax, points, col, label=False):
        line = np.asarray(points)
        ax.plot(
            *line.T,
            color=col,
            lw=2.4 if label else 2.1,
            solid_capstyle="round",
            ls=(0, (3, 2)) if label else "-",
            path_effects=[pe.withStroke(linewidth=3.7, foreground=ink, alpha=0.8)],
            zorder=3 if label else 2,
        )
        ax.scatter(
            *line.T, s=20, facecolor=col, edgecolor=ink, linewidth=0.85, zorder=4 if label else 2
        )

    for i, (ax, (title, mark)) in enumerate(zip(axs, panels, strict=True)):
        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            footprint = np.asarray(row["eave"]["ring"])
            mid = (footprint.min(0) + footprint.max(0)) / 2
            half = 0.57 * np.ptp(footprint, axis=0).max()
            ax.add_patch(
                Rectangle(
                    centre - extent,
                    2 * extent,
                    2 * extent,
                    facecolor="none",
                    edgecolor=gold,
                    linewidth=1.6,
                )
            )
            desc = "Original aerial"
        else:
            mid = centre
            half = extent
            if mark is not None:
                stroke(ax, mark["points"], blue)
            stroke(ax, ref, gold, True)
            if i == 1:
                desc = f"{focus['survey']['lengthM']:.2f} m marked"
            elif mark is None:
                desc = "No automatic match"
            else:
                desc = (
                    f"{mark['lengthM']:.2f} m drawn   ·   {mark['angleErrorDeg']:.1f}° error"
                    if i != 4
                    else f"{mark['lengthM']:.2f} m proposed   ·   {mark['angleErrorDeg']:.1f}° error"
                )
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] + half, mid[1] - half)
        ax.set_title(title, loc="left", fontsize=12, weight="semibold", color=ink, pad=7)
        ax.set_xlabel(desc, loc="left", fontsize=9.1, color=ink, labelpad=6)
    fig.suptitle(
        "Which junction follows the valley?",
        x=0.023,
        y=0.94,
        ha="left",
        fontsize=19,
        weight="semibold",
        color=ink,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=gold, marker="o", ls="--", label="Surveyed valley"),
            Line2D([0], [0], color=blue, marker="o", label="Model"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.015, 0.025),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.985,
        0.07,
        "Roof CEB10CFD   ·   Imagery and survey © swisstopo",
        ha="right",
        fontsize=9,
        color="#41595b",
    )
    fig.savefig(check.OUT / "survey-angle.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    run()

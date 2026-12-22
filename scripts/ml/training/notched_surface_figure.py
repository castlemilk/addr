"""Render the registered source and the two actual drawings in the same pixel frame."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as Patch
from PIL import Image

from . import notched_surface_trial as trial
from .notched_surface_corpus import load_split
from .small_eave_returns import read


def figure():
    summary = read(trial.OUT / "comparison.json")
    corpus = read(trial.OUT / "corpus.json")
    groups = {r["id"][3:11]: r for key in ("regression", "test") for r in load_split(corpus, key)}
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9), dpi=155)
    fig.patch.set_facecolor("#faf9f4")
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.045, top=0.88, hspace=0.23, wspace=0.06)
    fig.text(
        0.035,
        0.965,
        "Internal roof lines on notched buildings",
        fontsize=21,
        weight="bold",
        color="#19342c",
    )
    fig.text(
        0.035,
        0.931,
        "Same aerial and eave in each column. The blue fill shows a closed main face and gold shows an attached cover.",
        fontsize=10,
        color="#35463c",
    )
    for col, title in enumerate(("Original aerial", "Previous model", "Revised model")):
        axes[0, col].set_title(
            title, loc="left", fontsize=12, pad=6, weight="bold", color="#19342c"
        )
    for axes_row, uid in zip(axes, ("E463084E", "4AC15963", "3C23AE8F"), strict=True):
        r = groups[uid]
        eave = r["eave"]["ring"]
        x, y = zip(*eave, strict=True)
        cx, cy = (min(x) + max(x)) / 2, (min(y) + max(y)) / 2
        width = max(max(x) - min(x), 1.40 * (max(y) - min(y))) * 1.19
        height = width / 1.4
        with Image.open(r["image"]["path"]) as photo:
            for ax, arm in zip(axes_row, ("original", "before", "edited"), strict=True):
                ax.imshow(photo)
                if arm == "original":
                    n = len(r["internalLines"])
                    caption = f"{uid}  ·  " + (
                        "Four surveyed terrace steps" if n == 4 else "Surveyed single plane"
                    )
                else:
                    graph = read(trial.WORK / "frozen-drawings" / arm / (r["id"] + ".json"))
                    attachments = {a["id"] for a in graph.get("roofAttachments", [])}
                    for face in graph["roofFaces"]:
                        color = "#efbc46" if face["id"] in attachments else "#55cceb"
                        ax.add_patch(
                            Patch(
                                face["ring"],
                                closed=True,
                                facecolor=color,
                                edgecolor="none",
                                alpha=0.25,
                            )
                        )
                        if face["id"] in attachments:
                            ax.add_patch(
                                Patch(
                                    face["ring"], closed=True, fill=False, edgecolor=color, lw=1.6
                                )
                            )
                    ax.add_patch(Patch(eave, closed=True, fill=False, edgecolor="#69e2e4", lw=1.15))
                    for line in graph["lines"]:
                        px, py = zip(*line["points"], strict=True)
                        ax.plot(px, py, color="#3d2820", lw=2.2)
                        ax.plot(px, py, color="#ff997a", lw=1.2)
                    if arm == "before":
                        caption = f"{len(graph['lines'])} provisional folds"
                    elif graph.get("notchedSurfaceModel", {}).get("decision") == "closed-main":
                        caption = "One main face" + (" + 6.29 m² cover" if attachments else "")
                    else:
                        caption = (
                            f"Under review · {len(graph['lines'])} remaining fold proposal"
                            + ("" if len(graph["lines"]) == 1 else "s")
                        )
                ax.set_xlim(cx - width / 2, cx + width / 2)
                ax.set_ylim(cy + height / 2, cy - height / 2)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_xlabel(caption, fontsize=9, loc="left", labelpad=4, color="#293a31")
    if summary["run"]["corpus"] != corpus["version"]:
        raise ValueError("Report and figure reference different releases")
    fig.savefig(trial.OUT / "notched-roofs-before-after.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    figure()
    os._exit(0)

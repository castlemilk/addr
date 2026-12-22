"""Show a recovered branch and a remaining miss from the sealed stepped-roof comparison."""

import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import check_wing_valley_spans as check
from .small_eave_returns import digest, read


def run():
    matplotlib.use("Agg")
    import matplotlib.patheffects as strokes
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    report = read(check.OUT / "junctions.json")["roofs"]
    chosen = []
    for recover in (True, False):
        for uid, case in sorted(report.items()):
            if case["group"] != "stepped survey test":
                continue
            options = [
                m
                for m in case["baselineMisses"]
                if m["matched"] == recover
                and m["previous"] in ("noProposals", "noPairWithinTolerance")
                and (recover or m["withinHalfMetre"])
                and uid not in {c[0] for c in chosen}
            ]
            if options:
                chosen.append((uid, options[0], recover))
                break
    if not chosen:
        raise ValueError("No representative historical misses")
    frozen = {
        r["id"]: r
        for r in map(json.loads, (check.WORK / "predictions.jsonl").read_text().splitlines())
    }
    cases = {r["id"]: r for r in check.eaves.parent.population()}
    fig, axes = plt.subplots(
        len(chosen),
        4,
        figsize=(11.5, 3.65 * len(chosen) + 0.25),
        squeeze=False,
        layout="constrained",
    )
    fig.set_facecolor("#f8f7f2")
    for i, (uid, mark, recovered) in enumerate(chosen):
        r, p = cases[uid], frozen[uid]
        photo = Path(r["image"]["path"])
        if digest(photo) != r["image"]["sha256"]:
            raise ValueError("Aerial changed")
        with Image.open(photo) as im:
            rgb = np.asarray(im.convert("RGB"))
        g = r["metresPerPixel"]
        truth = [q["points"] for q in r["internalLines"] if q["kind"] == "valley"]
        index = mark["index"]
        line = np.asarray(truth[index])
        mid = line.mean(0)
        half = max(3.8 / g, np.ptp(line, axis=0).max() * 0.76)
        mid = np.maximum(half, np.minimum(mid, np.array(rgb.shape[1::-1]) - half))
        for j, ax in enumerate(axes[i]):
            ax.imshow(rgb, interpolation="nearest")
            if j == 0:
                eave = np.asarray(r["eave"]["ring"])
                centre = (eave.min(0) + eave.max(0)) / 2
                reach = max(np.ptp(eave, axis=0)) * 0.57
                ax.set_xlim(centre[0] - reach, centre[0] + reach)
                ax.set_ylim(centre[1] + reach, centre[1] - reach)
                ax.add_patch(
                    Rectangle(
                        mid - half,
                        2 * half,
                        2 * half,
                        linewidth=1.6,
                        facecolor="none",
                        edgecolor="#ffd861",
                    )
                )
            else:
                ax.set_xlim(mid[0] - half, mid[0] + half)
                ax.set_ylim(mid[1] + half, mid[1] - half)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            col = "#ffd861" if j == 1 else "#7df1e0"
            lines = [(line, True)] if j == 1 else []
            if j >= 2:
                arm = p["before" if j == 2 else "after"]
                matched = dict(
                    line_match_pairs(
                        [(np.array(x) * g).tolist() for x in truth],
                        [(np.array(x) * g).tolist() for x in arm],
                    )
                )
                lines = [(np.asarray(x), matched.get(index) == k) for k, x in enumerate(arm)]
            for path, focus in lines:
                ax.plot(
                    *path.T,
                    color=col if focus else "#ecebec",
                    lw=2.7 if focus else 1.15,
                    alpha=1 if focus else 0.73,
                    solid_capstyle="round",
                    path_effects=[
                        strokes.withStroke(linewidth=3.9 if focus else 2.1, foreground="#172326")
                    ],
                )
                if focus:
                    ax.scatter(
                        *path[[0, -1]].T,
                        s=14,
                        c=col,
                        edgecolors="#192624",
                        linewidths=0.7,
                        zorder=5,
                    )
            if i == 0:
                ax.set_title(
                    ("Original aerial", "Surveyed valley", "Earlier drawing", "Trained model")[j],
                    loc="left",
                    fontsize=13,
                    fontweight="semibold",
                    pad=8,
                )
            if j == 0:
                ax.set_xlabel(
                    (
                        "Partial match"
                        if recovered and not mark["precise"]
                        else "Matched"
                        if recovered
                        else "Still missed"
                    )
                    + "  ·  "
                    + uid.removeprefix("ID_")[:8],
                    ha="left",
                    x=0,
                    fontsize=11,
                    fontweight="semibold",
                    color="#26362e",
                )
            if j == 1:
                ax.set_xlabel(
                    f"{np.linalg.norm(line[1] - line[0]) * g:.2f} m marked",
                    ha="left",
                    x=0,
                    fontsize=10,
                )
    fig.suptitle(
        "Valleys where a smaller roof meets the main pitch",
        x=0.02,
        ha="left",
        fontsize=17,
        fontweight="semibold",
    )
    fig.supxlabel(
        "Gold shows the reference. Teal shows a matched drawing. Other drawn valleys are pale.     Imagery and survey © swisstopo.",
        fontsize=9,
        x=0.02,
        ha="left",
    )
    fig.savefig(check.OUT / "valley-comparison.png", dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    run()

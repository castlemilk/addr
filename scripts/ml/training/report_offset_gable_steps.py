"""Render paired native aerials and report the sealed automatic and review measurements."""

import matplotlib
import numpy as np

from ..scene_training import atomic_json
from . import check_gable_crest_alignment as final
from . import evaluate_offset_gable_steps as run
from . import report_gable_valley_roofs as style
from . import roof_return_judge as profile
from . import survey_valley_continuity as surface

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

panel = run.panel
subjects = ("2148533", "2148513")


def case_details(diffs, refs, rows):
    details = {}
    for uid in subjects:
        g = refs[uid]["g"]
        old = run.baseline(uid)["automatic"]
        layer = diffs[uid]["automatic"]
        (e,) = layer["offsetGableEdits"]
        truth = next(j for j in refs[uid]["physicalJoins"] if j["verified"])
        tip = np.asarray(e["edge"]) * g
        tg = np.asarray(truth["edge"]) * g
        tg = min((tg, tg[::-1]), key=lambda a: sum(np.linalg.norm(a - tip, axis=1)))
        original = {r["id"]: r for r in old["lines"]}
        changed = {r["id"]: r for r in layer["lines"]}
        ridges = []
        for i, key in enumerate(e["ridges"]):
            o = original.get(key)
            length = run.model.unit(np.asarray(o["points"]) * g)[1] if o else 0.0
            for ref in layer.get("gableCrestRefinements", []):
                if ref["method"] == "continuous_crest" and ref["ridge"] == key:
                    length += run.model.unit(np.asarray(ref["absorbed"]["points"]) * g)[1]
            line = np.asarray(changed[key]["points"]) * g
            end_error = (
                None
                if o is None
                else float(min(np.linalg.norm(np.asarray(o["points"]) * g - tg[i], axis=1)))
            )
            ridges.append(
                dict(
                    id=key,
                    beforeM=round(length, 3),
                    afterM=round(run.model.unit(line)[1], 3),
                    beforeTipErrorM=end_error,
                    afterTipErrorM=float(np.linalg.norm(tip[i] - tg[i])),
                )
            )
        outer = []
        for correction in layer.get("gableEaveEdits", []):
            idx = e["ridges"].index(correction["id"])
            ref_lines = [np.asarray(p) * g for p in truth["ridges"]]
            guide = min(ref_lines, key=lambda p: min(np.linalg.norm(p - tg[idx], axis=1)))
            far = guide[np.argmax(np.linalg.norm(guide - tg[idx], axis=1))]
            outer.append(
                {
                    **correction,
                    "initialErrorM": float(
                        np.linalg.norm(np.asarray(correction["oldEnd"]) * g - far)
                    ),
                    "finalErrorM": float(
                        np.linalg.norm(np.asarray(correction["newEnd"]) * g - far)
                    ),
                }
            )
        details[uid] = dict(
            ridges=ridges,
            outerEaves=outer,
            removed=[r["id"] for r in e["removed"]],
            stepValleys=[rows[uid]["automatic"][v]["atJoin"] for v in ("v25.1", "v26.2")],
            coveredRidgeM=[rows[uid]["automatic"][v]["ridgeM"] for v in ("v25.1", "v26.2")],
        )
    uid = "1973599"
    ds = run.inputs_for(uid)
    im, roof, g, b, orig = ds.inputs(uid)
    earlier = run.ev.bench.raw.points(uid, b, g, register=ds.EARLY)
    later = run.ev.bench.later.points(uid, b, g, register=ds.TEST_LATE)
    layer = run.baseline(uid)["automatic"]
    records = {}
    for r in layer["lines"]:
        if r["id"] not in ("direct-valley-1", "direct-valley-3"):
            continue
        p = np.asarray(r["points"]) * g
        u, length = run.model.unit(p)
        checks = []
        for cloud in (earlier, later):
            rel = cloud[:, :2] - p[0]
            samples = [
                profile.station(
                    rel @ u,
                    rel @ run.model.normal(u),
                    cloud[:, 2],
                    x,
                    min(0.62, max(0.33, 0.12 * length)),
                )
                for x in np.linspace(0.14, 0.86, 5) * length
            ]
            checks.append(
                dict(
                    profile=profile.Judge(cloud, g).profile(p),
                    stations=[v[0] if v else None for v in samples],
                    faces=surface.continuous_trough(cloud, p),
                )
            )
        records[r["id"]] = checks
    details[uid] = dict(arms=records, junctionChanged=uid in diffs and "automatic" in diffs[uid])
    return details


def figure(diffs, refs):
    fig = plt.figure(figsize=(11.0, 7.45), facecolor="#f6f6f1")
    fig.text(0.036, 0.953, "Ridges at the gable step", weight="bold", fontsize=21, color=style.INK)
    for i, title in enumerate(
        ["Survey reference", "Earlier drawing · v25.1", "New drawing · v26.2"]
    ):
        fig.text(0.038 + i * 0.322, 0.889, title, weight="bold", fontsize=12, color=style.INK)
    for index, uid in enumerate(subjects):
        im, _, g, _, orig = run.inputs_for(uid).inputs(uid)
        old = run.baseline(uid)["automatic"]
        changed = diffs[uid]["automatic"]
        truth = next(j for j in refs[uid]["physicalJoins"] if j["verified"])
        cen = np.mean(truth["edge"], axis=0)
        centre = cen + np.array([0.0, 1.9 if index == 0 else 0.15]) / g
        dx, dy = 7.7 / g, 5.75 / g
        bottom = 0.529 - 0.352 * index
        for col, layer in enumerate([None, old, changed]):
            ax = fig.add_axes([0.036 + col * 0.322, bottom, 0.31, 0.324])
            ax.imshow(
                orig, extent=(-0.5, im.width - 0.5, im.height - 0.5, -0.5), interpolation="nearest"
            )
            ax.set(xlim=(centre[0] - dx, centre[0] + dx), ylim=(centre[1] + dy, centre[1] - dy))
            ax.set_axis_off()
            if layer is None:
                for line in truth["ridges"]:
                    style.stroke(ax, line, "crest")
                style.stroke(ax, truth["edge"], "join")
            else:
                for r in layer["lines"]:
                    if r["kind"] == "ridge":
                        style.stroke(ax, r["points"], "crest")
                    elif r["kind"] == "valley":
                        style.stroke(ax, r["points"], "valley")
                for j in layer["gableAbutments"]:
                    style.stroke(ax, j["visibleJoinPoints"], "join")
            x, y = centre[0] - 0.88 * dx, centre[1] + 0.83 * dy
            ax.plot([x, x + 2 / g], [y, y], color="white", lw=2)
            ax.text(
                x + 1 / g,
                y - 0.035 * dy,
                "2 m",
                color="white",
                fontsize=7,
                ha="center",
                va="bottom",
                bbox=dict(fc="#18241e", alpha=0.7, pad=0.2, ec="none"),
            )
            if col == 0:
                ax.text(
                    0.025,
                    0.965,
                    uid,
                    transform=ax.transAxes,
                    color="white",
                    fontsize=10,
                    weight="bold",
                    va="top",
                    bbox=dict(fc="#14241e", alpha=0.86, pad=2, ec="none"),
                )
    handles = [
        Line2D(
            [],
            [],
            color=style.STYLE[k][0] if k != "join" else "#52665e",
            ls=style.STYLE[k][1],
            lw=3,
            label=t,
        )
        for k, t in (("crest", "Ridge"), ("valley", "Valley prediction"), ("join", "Gable step"))
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        frameon=False,
        ncol=3,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.035,
        "Christchurch 2025 aerial imagery © Toitū Te Whenua LINZ · CC BY 4.0",
        ha="center",
        fontsize=8,
        color=style.INK,
    )
    fig.savefig(
        panel.OUT / "comparison.jpg",
        dpi=155,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def other_steps(diffs, refs):
    audit = {}
    for uid in ("1962338", "2039746"):
        ds = run.inputs_for(uid)
        _, _, g, b, _ = ds.inputs(uid)
        early = run.ev.bench.raw.points(uid, b, g, register=ds.EARLY)
        late = run.ev.bench.later.points(
            uid, b, g, register=ds.TEST_LATE if ds is run.ev.data else ds.LATE
        )
        if uid == "1962338":
            layer = diffs[uid]["automatic"]
            (ed,) = layer["offsetGableEdits"]
            axes = []
            for key, pt in zip(ed["ridges"], np.asarray(ed["edge"]) * g, strict=True):
                row = next(row for row in layer["lines"] if row["id"] == key)
                xy = np.asarray(row["points"]) * g
                idx = np.argmin(np.linalg.norm(xy - pt, axis=1))
                u, length = run.model.unit(xy[[idx, 1 - idx]])
                axes.append(np.array([pt + u * min(4.65, length), pt]))
            axes[1] = axes[1][::-1]
        else:
            join = next(j for j in refs[uid]["physicalJoins"] if j["verified"])
            axes = np.asarray(join["ridges"]) * g
        audit[uid] = dict(
            ridgesM=[v.tolist() for v in axes],
            early=run.ev.previous.gables.blind_join(*axes, early),
            late=run.ev.previous.gables.blind_join(*axes, late),
        )
    return audit


def main():
    if run.read(final.SCORES)["perRoof"] != run.digest(final.ROWS):
        raise ValueError("Per-roof measurements changed")
    rows = {r["id"]: r for r in run.saved(final.ROWS)}
    _, refs, _ = run.scoring_data()
    diffs = final.current_drawings()
    details = case_details(diffs, refs, rows)
    details.update(other_steps(diffs, refs))
    atomic_json(panel.OUT / "case-measurements.json", details)
    figure(diffs, refs)
    print("Paired aerial comparison and case measurements written", flush=True)


if __name__ == "__main__":
    main()

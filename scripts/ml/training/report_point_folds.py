"""Show the disputed crests, actual laser returns and one-to-one results for both frozen drawings."""

import matplotlib
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from shapely.geometry import Point

from .. import roof_point_folds as model
from ..scene_training import atomic_json, atomic_text
from . import christchurch_roof_returns as raw
from . import evaluate_point_folds as score
from . import reserve_plane_roofs as fresh
from . import reserve_ridge_confirmation as prior
from . import roof_return_judge as independent
from . import roof_return_judge_data as newer
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .trace_height_ridges import inputs

matplotlib.use("Agg")
from matplotlib import pyplot as plt

COLOURS = {"ridge": "#10dbc2", "hip": "#53a7ff", "valley": "#ac8aeb", "removed": "#fe9a60"}
OLD = "#176c6c"
NEW = "#714a92"
LINKS = (
    "[2025 aerial photographs](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/)"
    " · [2020–21 building returns](https://data.linz.govt.nz/layer/d3W4HggwsqdVL7R/canterbury-christchurch-lidar-point-cloud-2020-2021/)"
    " · [2024–25 verification returns](https://data.linz.govt.nz/layer/d3Wpd6gJGx22xgb/canterbury-christchurch-lidar-point-cloud-2024-2025/)"
)
GROUPS = [
    [("2110512", "crest-hip-4", None), ("1955783", "wing-ridge-2", "height-ridge-88dfdc7235ef")],
    [("2079343", "detail-ridge-16", None), ("2030776", "wing-ridge-1", "crest-ridge-1")],
]


def longitudinal(ax, p, clouds, surface, g, audit):
    u, length = model.geometry.unit(p)
    n = np.array([-u[1], u[0]])
    x = np.linspace(0.12, 0.88, 9) * length
    for (label, cloud), colour in zip(clouds.items(), (OLD, NEW), strict=True):
        off = audit[label]["offset"]
        rel = cloud[:, :2] - p[0]
        s, d = rel @ u, rel @ n
        z = []
        for at in x:
            q = cloud[(abs(s - at) < 0.30) & (abs(d - off) < 0.23), 2]
            z.append(np.median(q) if len(q) else np.nan)
        values = np.asarray(z)
        ax.plot(x, values - np.nanmedian(values), "o-", ms=3, lw=1.6, color=colour, label=label)
    loc = p[0] + x[:, None] * u + 0.5 * g + surface.offset
    z = map_coordinates(surface.dsm, loc[:, ::-1].T, order=1)
    ax.plot(x, z - np.median(z), color="#ba6848", ls="--", lw=1.4, label="Later 1 m grid")
    audit["gridGrade"] = float(np.polyfit(x, z, 1)[0])
    ax.set_xlabel("Distance along the line (m)")
    ax.set_ylabel("Relative height (m)")
    ax.set_title("Height along the crest", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="best")


def transverse(ax, p, q, clouds, final, audit):
    u, _ = model.geometry.unit(p)
    n = np.array([-u[1], u[0]])
    if (q.mean(axis=0) - p[0]) @ n < 0:
        n = -n
    along = np.sort((q - p[0]) @ u)
    start, stop = max(0, along[0]), min(model.geometry.unit(p)[1], along[1])
    gap = float((q.mean(axis=0) - p[0]) @ n)
    off = float((final.mean(axis=0) - p[0]) @ n)
    for (label, cloud), colour in zip(clouds.items(), (OLD, NEW), strict=True):
        rel = cloud[:, :2] - p[0]
        s, d = rel @ u, rel @ n
        inside = (s > start + 0.09 * (stop - start)) & (s < stop - 0.09 * (stop - start))
        xs = np.arange(-1.25, gap + 1.25, 0.14)
        zs = []
        for at in xs:
            z = cloud[inside & (abs(d - at) < 0.135), 2]
            zs.append(np.median(z) if len(z) >= 3 else np.nan)
        ys = np.asarray(zs)
        ax.plot(xs, ys - np.nanmax(ys), ".-", color=colour, lw=1.7, ms=4, label=label)
    ax.axvline(0, color="#616974", lw=1, ls=":", label="Original long line")
    ax.axvline(gap, color="#bf5825", lw=1, ls="--", label="Short line")
    if abs(off) > 0.12:
        ax.axvline(off, color="#07816e", lw=1.25, label="Corrected line")
    audit["separationM"] = gap
    audit["shiftM"] = off
    ax.set_xlabel("Distance across the two lines (m)")
    ax.set_ylabel("Height below peak (m)")
    ax.set_title("Cross-section through both marks", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=6.8, loc="lower center", ncol=2)


def illustrate(group, records, filename):
    fig, axes = plt.subplots(
        2, 4, figsize=(13.2, 6.25), gridspec_kw={"width_ratios": [1, 1, 1, 1.23]}
    )
    audited = {}
    roster = {r["id"]: r for r in newer.selection()}
    for axrow, (uid, primary, short) in zip(axes, group, strict=True):
        im, roof, g, b = inputs(uid)
        c = cases.case(uid, "inspection", im, roof, g, b)
        old = raw.points(uid, b, g)
        current = newer.points(uid, b, g)
        clouds = {"2020–21 points": old, "2024–25 points": current}
        before = model.parent.predict(im, roof, g, c.history)
        after = model.apply(before, roof, g, old, im)
        if after["reviewCrests"]["pointPlaneEdits"] != records[uid]["edits"]["review"]:
            raise ValueError("The illustration differs from the scored model output")
        graphs = [{r["id"]: r for r in gr["reviewCrests"]["lines"]} for gr in (before, after)]
        focus = [primary] + ([short] if short else [])
        p = np.array(graphs[0][primary]["points"]) * g
        final = np.array(graphs[1][primary]["points"]) * g
        allp = np.concatenate([np.array(graphs[0][i]["points"]) * g for i in focus])
        centre = (allp.min(0) + allp.max(0)) / 2
        half = max(3.15, np.ptp(allp, axis=0).max() * 0.70)
        r = roster[uid]
        registry = read((prior if uid in newer.SUBJECTS else fresh).MANIFEST)
        path = prior.registered_path(r["tile"], registry["imagery"][r["tile"]])
        with rasterio.open(path) as ds:
            image = np.moveaxis(ds.read([1, 2, 3], window=Window(*r["window"])), 0, 2)
        for i, ax in enumerate(axrow[:3]):
            ax.imshow(
                image,
                extent=(-0.5 * g, (im.width - 0.5) * g, (im.height - 0.5) * g, -0.5 * g),
                interpolation="nearest",
            )
            ax.set(
                xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] + half, centre[1] - half)
            )
            ax.set_axis_off()
            ax.set_title(
                [f"{uid}  ·  Original aerial", "Before  ·  v20.1", "After  ·  v21"][i],
                loc="left",
                fontsize=10,
            )
            if i == 0:
                continue
            gr = graphs[i - 1]
            ids = list(focus)
            if uid == "1955783":
                ids.insert(0, "direct-valley-2")
            for k in ids:
                if k not in gr:
                    continue
                xy = np.asarray(gr[k]["points"]) * g
                ls = "--" if k == short else "-"
                col = COLOURS["removed" if k == short else gr[k]["kind"]]
                ax.plot(*xy.T, color="#1b2123", lw=3.1, linestyle=ls)
                ax.plot(*xy.T, color=col, lw=1.75, linestyle=ls)
        entry = audited[uid] = dict(
            id=primary,
            beforeType=graphs[0][primary]["kind"],
            afterType=graphs[1][primary]["kind"],
            lengthM=float(model.geometry.unit(p)[1]),
            afterLengthM=float(model.geometry.unit(final)[1]),
        )
        for label, cloud in clouds.items():
            s = model.fit(cloud, p)
            entry[label] = s.record() if s else None
        entry["laterCheckBefore"] = int(independent.Judge(current, g).classify([p / g])[0])
        entry["laterCheckAfter"] = int(independent.Judge(current, g).classify([final / g])[0])
        if short:
            q = np.asarray(graphs[0][short]["points"]) * g
            entry["shorterM"] = float(model.geometry.unit(q)[1])
            entry["shorterID"] = short
            entry["laterShortCheck"] = int(independent.Judge(current, g).classify([q / g])[0])
            sf = model.fit(current, final)
            entry["laterCrestOffsetAfterM"] = sf.offset if sf else None
            transverse(axrow[3], p, q, clouds, final, entry)
        else:
            longitudinal(axrow[3], p, clouds, c.judge, g, entry)
            entry["eaveDistancesM"] = [float(roof.boundary.distance(Point(pt / g)) * g) for pt in p]
            vertices = np.asarray(roof.exterior.coords) * g
            entry["cornerDistancesM"] = [
                float(np.linalg.norm(vertices - pt, axis=1).min()) for pt in p
            ]
        axrow[3].grid(axis="y", alpha=0.19)
        axrow[3].spines[["right", "top"]].set_visible(False)
        axrow[3].tick_params(labelsize=8)
    fig.subplots_adjust(left=0.015, right=0.989, top=0.94, bottom=0.14, hspace=0.49, wspace=0.14)
    fig.text(
        0.018,
        0.057,
        "Teal  ridge     Blue  hip     Purple  valley     Dashed orange  removed candidate",
        fontsize=9,
        color="#263b41",
    )
    fig.text(
        0.018,
        0.022,
        "Christchurch • 7.5 cm aerial and two laser flights • Toitū Te Whenua Land Information New Zealand, CC BY 4.0",
        fontsize=8,
        color="#485b60",
    )
    fig.savefig(
        score.REPORT / filename, dpi=150, bbox_inches="tight", pad_inches=0.12, facecolor="white"
    )
    plt.close(fig)
    return audited


def table(panel, bench):
    lines = [
        "| Drawing | Type | Reference lines | Covered length (m) | Misses | Confirmed false positives | Unresolved extras |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tier in score.TIERS:
        for kind in cases.KINDS:
            entry = panel[bench][tier]
            a, b = (entry[t][kind] for t in ("before", "after"))
            lines.append(
                f"| {'Automatic' if tier == 'automatic' else 'Including review'} | {kind.title()} | {a['reference']} | {a['lengthM']:.2f} → {b['lengthM']:.2f} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['unsupported']} → {b['unsupported']} |"
            )
    return lines


def generate():
    scores = read(score.SCORES)
    if scores["ledger"] != digest(score.LEDGER) or scores["model"] != digest(model.REGISTRATION):
        raise ValueError("Report inputs differ from the frozen evaluation")
    records = {r["id"]: r for r in saved(score.LEDGER)}
    named = illustrate(GROUPS[0], records, "two-roof-checks.jpg")
    examples = illustrate(GROUPS[1], records, "unseen-checks.jpg")
    atomic_json(
        score.REPORT / "laser-checks.json",
        {"model": scores["model"], "named": named, "examples": examples},
    )
    unseen = scores["sets"]["point-plane-test"]
    pair = unseen["dense"]["review"]
    text = [
        "# Roof ridges and hips checked against individual laser returns",
        "",
        "On 80 previously unseen stepped roofs across 53 Christchurch areas, v21 recovered two hip matches and removed eight confirmed false ridge or hip predictions from the review drawing. Ridge length held steady. Four close ridge pairs disappeared. Seven pairs still share a reference, and no new close pair appeared on any roof.",
        "",
        "## The two reported roofs",
        "",
        "**2110512.** The 3.18 m seam is a ridge. The two roof faces fall away on opposite sides while the crest itself has a 1.2% grade in the 2020–21 flight and 0.3% in 2024–25. The eave endpoint is 0.25 m from the footprint edge and 2.58 m from the nearest corner. The newer one-metre grid dips at that endpoint and suggested a grade around 23%. The earlier assessment mistook this for a hip. A separate sloping hip on the building measures 23–24% across flights and retains its hip label.",
        "",
        "**1955783.** The native aerial and both flights show one crown. V21 removes the 1.92 m stroke from the review drawing and shifts the 5.72 m ridge sideways by 0.48 m. The connected valley endpoint follows it. The later flight puts the corrected axis within 0.08 m of its measured crown. The automatic drawing did not contain this pair.",
        "",
        "![Original aerials, before and after drawings, and heights from both flights](two-roof-checks.jpg)",
        "",
        "| Named roof, review ridges | Covered length (m) | Misses | Confirmed false positives |",
        "|---|---:|---:|---:|",
    ]
    for uid in ("2110512", "1955783"):
        r = records[uid]["dense"]["review"]
        a, b = (r[q]["ridge"] for q in ("before", "after"))
        text.append(
            f"| {uid} | {a['lengthM']:.2f} → {b['lengthM']:.2f} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} |"
        )
    text += [
        "",
        "## Unseen roofs",
        "",
        "Both versions used the same aerials, footprints and earlier laser survey. Model rules and the independent scoring procedure were frozen before predictions on the 80 roofs. Footprints came from areas more than 250 m from previous imagery windows. The two reported roofs were excluded from these totals.",
        "",
        *table(unseen, "dense"),
        "",
        f"The later flight confirmed 109 photographed ridges across {unseen['withReference']['ridge']} roofs and 134 hips across {unseen['withReference']['hip']} roofs. Their reference lengths total 1,179.60 m. All 80 roofs contributed to false-positive checks. Close review ridge pairs went from {pair['before']['closeRidgePairs']} to {pair['after']['closeRidgePairs']}. Seven pairs still map to the same reference. The automatic layer had one close pair before and after.",
        "",
        "**2079343.** The model relabelled a 2.64 m ridge as a hip. Both flights measure a 33% longitudinal grade. The independent reference gained 2.49 m of hip coverage.",
        "",
        "**2030776.** The original one-metre scoring protocol loses a ridge match and 6.15 m when the shorter stroke is removed. Finer 2024–25 samples classify that stroke as a roof face and the longer stroke as a ridge. The full-length fit across the longer stepped wing is irregular, so its ends warrant review.",
        "",
        "![A new hip match and a disputed parallel on two unseen roofs](unseen-checks.jpg)",
        "",
        "## Cross-check against the one-metre verification grid",
        "",
        *table(unseen, "metreGrid"),
        "",
        "## Scoring and reproduction",
        "",
        "The main reference was built from visible aerial segments using five transverse profiles of individual building returns on the later flight. A crest needs opposite falling flanks. Its longitudinal grade distinguishes a hip from a ridge. Sparse stations and borderline grades are left unresolved. Near-coincident optical edges of the same type are consolidated. This reference measures photographically visible folds with sufficient laser support. It is partial and contains no human tracings.",
        "",
        "A match needs the correct type, a maximum 10° angular difference, a 0.5 m lateral tolerance and at least half of each line overlapping. Each prediction can match one reference. Length is the supported part of each matched reference. Confirmed false positives are unmatched lines contradicted by the later survey or duplicates of an already matched line. Additional survey-supported lines outside the photo reference and unresolved lines have separate counts in the full results.",
        "",
        "The model fits two adjoining planes to original building returns. It only retypes machine lines when both faces and their longitudinal grade are clear. It removes a shorter parallel when a single supported crest explains the shared span, and centres a surviving ridge when both halves and a photographed seam agree. It preserves connected endpoints and human marks. Its scope is the registered Christchurch prediction command. Roofs with missing point evidence retain the earlier model drawing.",
        "",
        "Run `task property:roof-network:trace-height-ridges CLI_ARGS=\"1955783 --version v21\"` for the point-verified drawing. Add `--version v20.1` in the arguments for the archived drawing. `task property:roof-network:evaluate-point-folds` reproduces the source caches, comparison and figures.",
        "",
        "The paired flights and aerials are by Toitū Te Whenua Land Information New Zealand and the survey providers, CC BY 4.0. "
        + LINKS,
        "",
        "[Full scores](scores.json) · [Per-roof comparisons and model edits](per-roof.json.gz) · [Measured profiles](laser-checks.json)",
        "",
        "The follow-up traces the endpoints on 2030776 and checks all seven shared crests against both flights. [Endpoint drawings and the 72-roof comparison](../crest-endpoints-v22/README.md)",
        "",
    ]
    atomic_text(score.REPORT / "README.md", "\n".join(text))


if __name__ == "__main__":
    generate()

"""Make the one-to-one human and survey matches inspectable on their registered native photos."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import check_colour_edge_junctions as prior
from .report_roof_faces import NAMES
from .small_eave_returns import digest, read, write
from .train_valley_colour_spans import OUT, WORK
from .valley_span_metrics import measure

CAMBRIDGE = "0ead4a2d63f58042"
FOCUS = prior.previous.FOCUS


def nearest(q, lines, g):
    if not lines:
        return None

    def error(i):
        line = np.asarray(lines[i])
        tip = min(np.linalg.norm(q - x, axis=1).max() * g for x in (line, line[::-1]))
        d = prior.previous.detail(line, q, g)
        return tip + 0.035 * d["angleErrorDeg"]

    j = min(range(len(lines)), key=error)
    return j if error(j) <= 2.8 else None


def compare_marks(row, drawing):
    g = row["metresPerPixel"]
    refs = [q["points"] for q in row["internalLines"] if q["kind"] == "valley"]

    def scaled(points):
        return (np.asarray(points).reshape(-1, 2, 2) * g).tolist()

    arms = {k: drawing[k] for k in ("before", "after")}
    pair = {k: dict(line_match_pairs(scaled(refs), scaled(lines))) for k, lines in arms.items()}
    marks = []
    for i, q in enumerate(map(np.array, refs)):
        mark = dict(points=q.tolist(), lengthM=float(np.linalg.norm(q[1] - q[0]) * g))
        for k, lines in arms.items():
            j = pair[k].get(i)
            closest = j if j is not None else nearest(q, lines, g)
            stats = measure(scaled([q]), scaled(lines))
            detail = prior.previous.detail(lines[closest] if closest is not None else None, q, g)
            mark[k] = dict(
                match=j is not None, index=closest, coveredM=stats["coveredM"], line=detail
            )
        marks.append(mark)
    return marks


def save_figure(records):
    import matplotlib.patheffects as pe
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    by_key = {r["key"]: (r, f[0]) for r, f in records}
    figure = Figure(figsize=(10.2, 6.1), dpi=150, facecolor="#f6f6f0")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    figure.subplots_adjust(left=0.055, right=0.98, top=0.79, bottom=0.085, hspace=0.37, wspace=0.09)
    figure.text(
        0.054,
        0.96,
        "Valley junctions on the original aerials",
        fontsize=18,
        weight="bold",
        color="#203b35",
    )
    style = [pe.Stroke(linewidth=3.7, foreground="#183834"), pe.Normal()]
    reference = dict(
        color="#ffdc60", marker="D", markersize=4, linestyle=(0, (4, 3)), linewidth=1.6
    )
    model = dict(color="#59efff", marker="o", markersize=4.5, linewidth=2)
    figure.legend(
        [
            Line2D([], [], **reference, path_effects=style),
            Line2D([], [], **model, path_effects=style),
        ],
        ["Signed edit or survey", "Automatic drawing"],
        loc="upper left",
        bbox_to_anchor=(0.052, 0.927),
        frameon=False,
        ncol=2,
        borderaxespad=0,
        fontsize=9,
    )
    for col, (key, j, heading) in enumerate(
        (
            ("swiss", 4, "Withdrawn valley · Swiss survey"),
            ("swiss", 2, "Angled valley · Swiss survey"),
            ("cambridge", 0, "24 Cambridge · signed edit"),
        )
    ):
        roof, source = by_key[key]
        mark = roof["marks"][j]
        ref = np.asarray(mark["points"])
        extent = np.concatenate(
            [ref, *[mark[k]["line"]["points"] for k in ("before", "after") if mark[k]["line"]]]
        )
        centre = (extent.min(0) + extent.max(0)) / 2
        half = max(np.ptp(extent, axis=0).max() * 0.65, 1.15 / roof["g"])
        x, y = centre
        box = (
            int(np.floor(x - half * 1.20)),
            int(np.floor(y - half)),
            int(np.ceil(x + half * 1.20)),
            int(np.ceil(y + half)),
        )
        with Image.open(source["path"]) as im:
            pixels = np.array(im.crop(box))
        for row, arm in enumerate(("before", "after")):
            ax = axes[row, col]
            ax.imshow(
                pixels,
                extent=(box[0] - 0.5, box[2] - 0.5, box[3] - 0.5, box[1] - 0.5),
                interpolation="nearest",
                aspect="equal",
            )
            stats = mark[arm]
            if stats["line"]:
                ax.plot(*np.asarray(stats["line"]["points"]).T, **model, path_effects=style)
            ax.plot(*ref.T, **reference, path_effects=style)
            ax.set_axis_off()
            detail = f"{stats['coveredM']:.2f} / {mark['lengthM']:.2f} m"
            if stats["line"]:
                detail += f"   ·   {stats['line']['angleErrorDeg']:.2f}° off"
            ax.text(
                0.5,
                -0.055,
                detail,
                transform=ax.transAxes,
                va="top",
                ha="center",
                fontsize=8.5,
                color="#27443c",
            )
            if row == 0:
                ax.set_title(heading, fontsize=10, weight="bold", color="#203b35", pad=7)
            if col == 0:
                ax.text(
                    -0.065,
                    0.50,
                    arm.capitalize(),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    weight="bold",
                    fontsize=10,
                )
    figure.savefig(OUT / "human-match-review.png", facecolor=figure.get_facecolor())


def write_interactive(records, out):
    cases = [case for case, _ in records]
    for case, files in records:
        ring = np.array(case["ring"])
        margin = max(12, round(3.5 / case["g"]))
        lo = np.maximum(np.floor(ring.min(0)).astype(int) - margin, 0)
        hi = np.minimum(np.ceil(ring.max(0)).astype(int) + margin + 1, case["size"])
        case["origin"] = lo.tolist()
        case["images"] = []
        for f in files:
            with Image.open(f["path"]) as im:
                crop = im.crop((*lo, *hi))
                stream = io.BytesIO()
                crop.save(stream, format="PNG")
            case["images"].append(
                "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
            )
    template = Path(__file__).with_name("valley_match_review.html").read_text()
    (out / "review.html").write_text(
        template.replace(
            "__MATCH_DATA__",
            json.dumps(cases, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        )
    )


def collect():
    seal = read(WORK / "seal.json")
    if digest(WORK / "predictions.jsonl") != seal["predictions"]:
        raise ValueError("Unsealed comparison")
    ds = {r["id"]: r for r in map(json.loads, (WORK / "predictions.jsonl").open())}
    extra_roofs = sorted(
        r["id"]
        for r in read(OUT / "comparison.json")["changedRoofs"]
        if r["after"]["false"] > r["before"]["false"] and r["after"]["marked"] == 0
    )
    records = []
    allmarks = []
    for row in prior.parent.eaves.parent.population():
        d = ds[row["id"]]
        g = row["metresPerPixel"]
        human = row["split"] == "human-evaluation"
        step = not human and prior.parent.eaves.parent.stepped(row)
        marks = compare_marks(row, d)
        allmarks.extend(
            dict(id=row["id"], stepped=step, human=human, index=j, **q) for j, q in enumerate(marks)
        )
        additional = row["id"] in extra_roofs
        if not human and row["id"] != FOCUS and not additional:
            continue
        frame = row["image"]
        files = [frame]
        if row.get("registeredPhoto"):
            files.append(row["registeredPhoto"])
        for file in files:
            if digest(Path(file["path"])) != file["sha256"]:
                raise ValueError("Source aerial changed")
        obj = dict(
            id=row["id"],
            key="cambridge" if row["id"] == CAMBRIDGE else "swiss" if not human else row["id"],
            name=NAMES.get(row["id"], "Swiss stepped roof"),
            source="Signed human edit" if human else "Swiss roof survey",
            complete=not human or row.get("foldsComplete", False),
            g=g,
            ring=row["eave"]["ring"],
            marks=marks,
            before=d["before"],
            after=d["after"],
            photos=[f["sha256"] for f in files],
            size=[frame["width"], frame["height"]],
            hitsBefore=sum(m["before"]["match"] for m in marks),
            hitsAfter=sum(m["after"]["match"] for m in marks),
            scene=row["spatialGroup"],
            defaultMark=0 if human else 4,
        )
        if additional:
            old = {prior.previous.key(p) for p in d["before"]}
            obj.update(
                key=f"extra-{extra_roofs.index(row['id']) + 1}",
                name="Swiss roof with an extra valley",
                defaultMark=0,
                surveyedFolds=[
                    {"points": q["points"], "kind": q["kind"]} for q in row["internalLines"]
                ],
                extras=[
                    dict(
                        points=p,
                        lengthM=float(np.linalg.norm(np.diff(p, axis=0)) * g),
                        before=dict(index=None, line=None),
                        after=dict(index=i, line=dict(points=p)),
                    )
                    for i, p in enumerate(d["after"])
                    if prior.previous.key(p) not in old
                ],
            )
        records.append((obj, files))
    records.sort(
        key=lambda v: 0 if v[0]["key"] == "cambridge" else 1 if v[0]["key"] == "swiss" else 2
    )
    cases = [c for c, _ in records]
    before = json.loads((prior.OUT / "branch-audit.json").read_bytes())["pictured"]
    swiss = next(r for r in cases if r["key"] == "swiss")
    prev = next(
        r for r in map(json.loads, (prior.WORK / "predictions.jsonl").open()) if r["id"] == FOCUS
    )
    oldline = max(
        prev["before"],
        key=lambda p: measure(
            [(np.array(swiss["marks"][4]["points"]) * swiss["g"]).tolist()],
            [(np.array(p) * swiss["g"]).tolist()],
        )["coveredM"],
    )
    swiss["historical"] = dict(
        mark=4, points=oldline, coveredM=before["markedLengthByValleyM"]["before"][4]
    )
    # Use the benchmark's own continuous-length score. Inclusion-exclusion measures whether
    # today's support covers the very same portion of the reference that the old stroke covered.
    g = swiss["g"]
    reference = (np.asarray([swiss["marks"][4]["points"]]) * g).tolist()
    for arm in ("before", "after"):
        both = (np.asarray([oldline, *swiss[arm]]) * g).tolist()
        old_m = swiss["historical"]["coveredM"]
        retained = old_m + swiss["marks"][4][arm]["coveredM"] - measure(reference, both)["coveredM"]
        swiss["historical"][arm + "RetainedM"] = float(np.clip(retained, 0, old_m))
    summary = dict(
        steppedPrecise={
            k: sum(
                m[k]["match"] and max(m[k]["line"]["endpointErrorsM"]) <= 0.5
                for m in allmarks
                if m["stepped"]
            )
            for k in ("before", "after")
        },
        swiss=swiss["marks"],
        cambridge=cases[0]["marks"],
    )
    write(
        OUT / "human-matching.json",
        dict(referenceSets=cases, **{k: v for k, v in summary.items() if k == "steppedPrecise"}),
    )
    save_figure(records)
    write_interactive(records, OUT)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    collect()

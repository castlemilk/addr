"""Show matching survey and human lines on the photographs from the frozen run."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import check_valley_plane_context as check
from .prepare_valley_junction_pairs import cross_section
from .review_valley_colour_spans import CAMBRIDGE, compare_marks, write_interactive
from .small_eave_returns import digest, read, write
from .train_valley_plane_context import OUT
from .valley_span_metrics import measure


def junction_sheet(roof, source):
    from matplotlib import patheffects
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    marks = [
        (i + 1, m)
        for i, m in enumerate(roof["marks"])
        if m.get("candidateReview", {}).get("reason") == "matching candidate"
    ]
    if not marks:
        return
    figure = Figure(figsize=(8.8, 1.6 + 2.45 * len(marks)), dpi=150, facecolor="#f7f6ef")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(marks), 2, squeeze=False)
    figure.subplots_adjust(top=0.83, bottom=0.08, left=0.06, right=0.96, wspace=0.06, hspace=0.43)
    figure.text(0.06, 0.96, roof["name"], weight="bold", size=19, color="#203b35", va="top")
    figure.text(
        0.06, 0.90, "Skipped valleys on the original aerial", size=12, color="#304c43", va="top"
    )
    axes[0, 0].set_title("Original aerial", loc="left", fontsize=10)
    axes[0, 1].set_title(
        "Signed edit (gold) and undrawn candidate (magenta)", loc="left", fontsize=10
    )
    with Image.open(source["path"]) as photo:
        for panels, (number, m) in zip(axes, marks, strict=True):
            ref = np.asarray(m["points"])
            candidate = np.asarray(m["candidateReview"]["points"])
            bounds = np.vstack([ref, candidate])
            centre = (bounds.min(0) + bounds.max(0)) / 2
            half = max(np.ptp(bounds, axis=0).max() * 0.7, 1.8 / roof["g"])
            a, b = np.floor(centre - [half * 1.5, half]).astype(int)
            c, d = np.ceil(centre + [half * 1.5, half]).astype(int)
            tile = np.asarray(photo.crop((a, b, c, d)))
            for ax in panels:
                ax.imshow(
                    tile, extent=(a - 0.5, c - 0.5, d - 0.5, b - 0.5), interpolation="nearest"
                )
                ax.set_axis_off()
            for points, color, style, marker in (
                (ref, "#ffdc60", "--", "D"),
                (candidate, "#efaaff", ":", "o"),
            ):
                panels[1].plot(
                    *points.T,
                    color=color,
                    linestyle=style,
                    linewidth=1.65,
                    marker=marker,
                    markersize=4.3,
                    path_effects=[
                        patheffects.Stroke(linewidth=3, foreground="#173639"),
                        patheffects.Normal(),
                    ],
                )
            panels[0].text(
                0,
                -0.06,
                f"Valley {number}  ·  {m['lengthM']:.2f} m marked",
                transform=panels[0].transAxes,
                va="top",
                fontsize=10,
            )
            gap = m["candidateReview"]["endpointErrorM"]
            panels[1].text(
                0,
                -0.06,
                f"Larger endpoint error  {gap:.2f} m",
                transform=panels[1].transAxes,
                va="top",
                fontsize=10,
            )
    figure.savefig(OUT / "greenville-junctions.png")


def extra(points, g, arms):
    result = dict(points=points, lengthM=float(np.linalg.norm(np.diff(points, axis=0)) * g))
    key = check.prior.baseline.previous.key
    for arm, lines in arms.items():
        index = next((i for i, p in enumerate(lines) if key(p) == key(points)), None)
        result[arm] = dict(
            index=index, line=dict(points=lines[index]) if index is not None else None
        )
    return result


def build():
    comparison = read(OUT / "comparison.json")
    with gzip.open(OUT / "predictions.jsonl.gz", "rb") as f:
        raw = f.read()
        if hashlib.sha256(raw).hexdigest() != comparison["seal"]["predictions"]:
            raise ValueError("Photo review needs the sealed predictions")
    drawings = {v["id"]: v for v in map(json.loads, raw.splitlines())}
    pending = {(r["id"], r["valley"]): r for r in read(OUT / "review.json")["misses"]}
    original = read(check.prior.OUT / "human-matching.json")["referenceSets"]
    cases = {r["id"]: r for r in original}
    representative = sorted(
        (
            r
            for r in comparison["changedRoofs"]
            if r["group"] == "stepped survey test"
            and r["before"]["marked"] == 0
            and r["before"]["false"] > r["after"]["false"]
            and r["id"] not in cases
        ),
        key=lambda v: (v["after"]["false"] - v["before"]["false"], v["id"]),
    )
    example = representative[0]["id"] if representative else None
    records = []
    for row in check.prior.baseline.parent.eaves.parent.population():
        uid = row["id"]
        if uid not in cases and uid != example:
            continue
        d = drawings[uid]
        arms = {k: d[k] for k in ("before", "after")}
        g = row["metresPerPixel"]
        photos = [q for q in (row["image"], row.get("registeredPhoto")) if q]
        for q in photos:
            if digest(Path(q["path"])) != q["sha256"]:
                raise ValueError("Review photograph changed on " + uid)
        if uid == example:
            b = arms["after"]
            key = check.prior.baseline.previous.key
            after = {key(p) for p in b}
            obj = dict(
                id=uid,
                key="removed",
                name="Stepped roof with withdrawn valleys",
                source="Swiss roof survey",
                g=g,
                complete=True,
                ring=row["eave"]["ring"],
                size=[photos[0]["width"], photos[0]["height"]],
                photos=[p["sha256"] for p in photos],
                scene=row["spatialGroup"],
                defaultMark=0,
                surveyedFolds=[
                    dict(points=q["points"], kind=q["kind"]) for q in row["internalLines"]
                ],
                extras=[dict(points=p) for p in arms["before"] if key(p) not in after],
            )
        else:
            obj = cases[uid]
            if [p["sha256"] for p in photos] != obj["photos"]:
                raise ValueError("Mismatch with earlier photo review")
        marks = compare_marks(row, d)
        for number, mark in enumerate(marks, 1):
            if missed := pending.get((uid, number)):
                mark["candidateReview"] = dict(
                    points=missed["candidate"],
                    reason=missed["bucket"],
                    endpointErrorM=missed["candidateEndpointErrorM"],
                )
        obj.update(
            **arms,
            marks=marks,
            hitsBefore=sum(q["before"]["match"] for q in marks),
            hitsAfter=sum(q["after"]["match"] for q in marks),
        )
        if "extras" in obj:
            obj["extras"] = [extra(e["points"], g, arms) for e in obj["extras"]]
            for e in obj["extras"]:
                section = cross_section(e["points"], row)
                e["surveySection"] = section
                if section.get("onePlane"):
                    e["note"] = (
                        f"The survey puts {section['dominantPlaneShare'] * 100:.0f}% of a 0.90 m strip "
                        f"around this line on a single {section['dominantPitchDeg']:.1f}° roof plane. "
                        "Toggle the model to inspect the visible edge."
                    )
        if uid == CAMBRIDGE and d["ambiguousReturns"]:
            live = check.prior.baseline.previous.key
            current = read(check.prior.OUT / "scene-regressions.json")["cambridge"]["points"]
            if live(marks[0]["after"]["line"]["points"]) == live(current):
                witnesses = d["ambiguousReturns"]
                # The short upper connector is identified by its actual model line in the audit.
                matching = [q for q in witnesses if live(q["points"]) == live(current)]
                if matching:
                    best = max(matching[0]["witnesses"], key=lambda q: q["overlapM"])
                    marks[0]["note"] = (
                        f"The aerial shows two edges {best['widthM']:.2f} m apart along "
                        f"{best['overlapM']:.2f} m of this straight connector. "
                        "The signed valley crosses them at a different angle. Its outlet needs a human check."
                    )
        if historical := obj.get("historical"):
            ref = (np.asarray([marks[historical["mark"]]["points"]]) * g).tolist()
            for arm, lines in arms.items():
                both = (np.asarray([historical["points"], *lines]) * g).tolist()
                amount = (
                    historical["coveredM"]
                    + marks[historical["mark"]][arm]["coveredM"]
                    - measure(ref, both)["coveredM"]
                )
                historical[arm + "RetainedM"] = float(np.clip(amount, 0, historical["coveredM"]))
        records.append((obj, photos))
    rank = {"extra-1": 0, "removed": 1, "cambridge": 2, "swiss": 3}
    records.sort(key=lambda pair: (rank.get(pair[0]["key"], 4), pair[0]["name"]))
    write(OUT / "human-matching.json", dict(referenceSets=[obj for obj, _ in records]))
    for obj, photos in records:
        if obj["name"] == "7 Greenville Street":
            junction_sheet(obj, photos[0])
    write_interactive(records, OUT)


if __name__ == "__main__":
    build()

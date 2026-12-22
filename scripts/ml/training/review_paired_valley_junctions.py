"""Show signed valleys, the automatically ranked partner and the reference-matching alternative."""

import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import check_paired_valley_junctions as check
from .prepare_valley_junction_pairs import cross_section
from .review_valley_colour_spans import compare_marks, write_interactive
from .review_valley_plane_context import extra
from .small_eave_returns import digest, read, write
from .train_paired_valley_junctions import OUT, WORK
from .valley_span_metrics import measure

GREENVILLE = "4fa078ff5ac6a8d4"


def sheet(roof, photo):
    from matplotlib import patheffects
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 5.7), dpi=140, facecolor="#f7f7f1")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.035, right=0.98, bottom=0.045, top=0.82, wspace=0.055, hspace=0.21)
    fig.text(0.035, 0.956, roof["name"], weight="bold", color="#234339", size=17)
    fig.text(
        0.035,
        0.90,
        "Human edit in gold. Orange shows the model’s first choice at the junction.",
        size=10,
    )
    titles = ("Native aerial", "First choice and human edit", "Closest archived proposal")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, loc="left", fontsize=9)
    with Image.open(photo["path"]) as im:
        for number, panels in zip((2, 4), axes, strict=True):
            m = roof["marks"][number - 1]
            ref = np.array(m["points"])
            best = m.get("blindPartner", {}).get("points")
            matching = m.get("candidateReview", {}).get("points")
            points = np.concatenate([np.asarray(p) for p in (ref, best, matching) if p is not None])
            centre = (points.max(0) + points.min(0)) / 2
            scale = max(1.7 / roof["g"], np.ptp(points[:, 0]) * 0.60, np.ptp(points[:, 1]) * 0.77)
            a, b = np.floor(centre - [scale, 0.77 * scale]).astype(int)
            c, d = np.ceil(centre + [scale, 0.77 * scale]).astype(int)
            tile = np.asarray(im.crop((a, b, c, d)))
            for ax in panels:
                ax.imshow(
                    tile, extent=(a - 0.5, c - 0.5, d - 0.5, b - 0.5), interpolation="nearest"
                )
                ax.set_axis_off()
            panels[0].text(
                0.035,
                0.05,
                f"Valley {number}  ·  {m['lengthM']:.2f} m",
                transform=panels[0].transAxes,
                color="white",
                fontsize=9,
                bbox=dict(facecolor="#1b3535", edgecolor="none", alpha=0.88),
            )
            for ax, path, colour in (
                (panels[1], best, "#ff9968"),
                (panels[2], matching, "#eba6ff"),
            ):
                for xy, col, style in ((path, colour, "-"), (ref, "#ffdd63", "--")):
                    if xy is not None:
                        ax.plot(
                            *np.asarray(xy).T,
                            color=col,
                            linewidth=1.8,
                            linestyle=style,
                            marker="o",
                            markersize=3,
                            path_effects=[
                                patheffects.Stroke(linewidth=3.0, foreground="#263637"),
                                patheffects.Normal(),
                            ],
                        )
    fig.savefig(OUT / "greenville-review.png")


def build():
    seal = read(WORK / "seal.json")
    if digest(WORK / "predictions.jsonl") != seal["predictions"]:
        raise ValueError("Unsigned model predictions")
    with gzip.open(OUT / "predictions.jsonl.gz", "rt") as f:
        drawings = {q["id"]: q for q in map(json.loads, f)}
    diagnosis = read(OUT / "review.json")
    archived = {
        (r["id"], r["valley"]): r for r in read(check.previous.OUT / "review.json")["misses"]
    }
    original = read(check.previous.OUT / "human-matching.json")["referenceSets"]
    cases = {q["id"]: q for q in original if q["key"] != "removed"}
    changed = read(OUT / "comparison.json")["changedRoofs"]
    clean = [
        q
        for q in changed
        if q["group"] == "stepped survey test"
        and q["before"]["marked"] == 0
        and q["after"]["false"] < q["before"]["false"]
        and q["id"] not in cases
    ]
    clean.sort(key=lambda q: (q["after"]["unsupportedM"] - q["before"]["unsupportedM"], q["id"]))
    exemplar = clean[0]["id"] if clean else None
    records = []
    for row in check.previous.prior.baseline.parent.eaves.parent.population():
        key = row["id"]
        if key not in cases and key != exemplar:
            continue
        d = drawings[key]
        g = row["metresPerPixel"]
        photos = [v for v in (row["image"], row.get("registeredPhoto")) if v]
        if any(digest(Path(v["path"])) != v["sha256"] for v in photos):
            raise ValueError("Review photograph changed")
        arms = {k: d[k] for k in ("before", "after")}
        if key in cases:
            obj = cases[key]
        else:
            obj = dict(
                id=key,
                key="withdrawn",
                name="Stepped roof with a withdrawn valley",
                source="Swiss roof survey",
                complete=True,
                g=g,
                scene=row["spatialGroup"],
                ring=row["eave"]["ring"],
                size=[photos[0]["width"], photos[0]["height"]],
                photos=[q["sha256"] for q in photos],
                defaultMark=0,
                extras=[q for q in d["changes"] if q["action"] == "withdraw"],
                surveyedFolds=[
                    dict(kind=q["kind"], points=q["points"]) for q in row["internalLines"]
                ],
            )
        if obj["photos"] != [q["sha256"] for q in photos]:
            raise ValueError("Registration differs from the signed comparison")
        marks = compare_marks(row, d)
        for case in diagnosis["local"].get(key, {}).get("misses", []):
            mark = marks[case["mark"] - 1]
            if case["rank"] is None:
                mark["candidateReview"] = dict(
                    description="The second-branch search produced no matching proposal on this roof."
                )
                continue
            mark["blindPartner"] = case["bestAtJunction"]
            earlier = archived.get((key, case["mark"]), {})
            closest = (
                earlier.get("bucket") == "matching candidate"
                and earlier["candidateEndpointErrorM"] < case["endpointErrorM"]
            )
            points = earlier["candidate"] if closest else case["points"]
            gap = earlier["candidateEndpointErrorM"] if closest else case["endpointErrorM"]
            mark["candidateReview"] = dict(
                points=points,
                endpointErrorM=gap,
                description=(
                    f"At this junction the first matching proposal ranked {case['rankAtJunction']} of "
                    f"{case['offersAtJunction']}. Its larger endpoint error was {case['endpointErrorM']:.2f} m. "
                    + (
                        "A matching line reached the review shortlist."
                        if case["shortlisted"]
                        else "The review shortlist missed this valley."
                    )
                    + (
                        f" The earlier candidate bank contained a line within {gap:.2f} m at both ends. "
                        "It was located using the signed edit after scoring."
                        if closest
                        else ""
                    )
                    + " Toggle the orange first choice and the magenta reference-matching proposal."
                ),
            )
        if "extras" in obj:
            obj["extras"] = [extra(q["points"], g, arms) for q in obj["extras"]]
            for e in obj["extras"]:
                section = cross_section(e["points"], row)
                if section.get("onePlane"):
                    e["note"] = (
                        f"The survey puts this 90 cm strip on one plane pitched at {section['dominantPitchDeg']:.1f}°."
                    )
        if h := obj.get("historical"):
            m = marks[h["mark"]]
            for a, lines in arms.items():
                ref = (np.asarray([m["points"]]) * g).tolist()
                both = (np.asarray([h["points"], *lines]) * g).tolist()
                retained = h["coveredM"] + m[a]["coveredM"] - measure(ref, both)["coveredM"]
                h[a + "RetainedM"] = float(np.clip(retained, 0, h["coveredM"]))
        obj.update(
            **arms,
            marks=marks,
            hitsBefore=sum(q["before"]["match"] for q in marks),
            hitsAfter=sum(q["after"]["match"] for q in marks),
        )
        records.append((obj, photos))
        if key == GREENVILLE:
            sheet(obj, photos[0])
    records.sort(
        key=lambda v: (
            0 if v[0]["id"] == GREENVILLE else 1 if v[0]["key"] == "withdrawn" else 2,
            v[0]["name"],
        )
    )
    write(OUT / "human-matching.json", dict(referenceSets=[q for q, _ in records]))
    write_interactive(records, OUT)


if __name__ == "__main__":
    build()

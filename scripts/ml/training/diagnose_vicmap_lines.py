"""Audit frozen local misses against the blind candidate pool and render a Vicmap comparison."""

import csv
import json
from collections import Counter

import numpy as np
from shapely.geometry import Polygon

from .. import vicmap_fold_support as support
from .. import vicmap_seam_candidates as seams
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as corpus
from .mooroolbark_vicmap_trial import image


def key(points):
    return tuple(sorted(tuple(np.round(p, 3)) for p in (points[0], points[-1])))


def audit():
    card = json.loads((corpus.REPORT / "weights.json").read_text())
    seal = json.loads((corpus.REPORT / "freeze.json").read_text())
    if seal["localCheckpointSha256"] != corpus.digest(
        (corpus.REPORT / "weights.json").read_bytes()
    ):
        raise ValueError("Run the judge on the frozen checkpoint before diagnosing")
    refs = {r["id"]: r for r in corpus.records(corpus.SURVEY / "human-evaluation.jsonl")}
    data = [r for r in corpus.records(corpus.REPORT / "corpus.jsonl") if r["split"] == "test"]
    findings = []
    examples = {}
    for row in data:
        uid = row["id"]
        ref = refs[uid]
        shell = Polygon(row["rings"][0], row["rings"][1:])
        scene = corpus.frame(row["scene"], ref["sourceModelSignature"], ref["image"]["sha256"])
        truth = [
            dict(kind=q["kind"], points=corpus.world(q["points"], scene) - row["bounds"][:2])
            for q in ref["internalLines"]
        ]
        raw = json.loads((corpus.WORK / "baseline" / (uid + ".json")).read_text())
        local_path = corpus.WORK / "local" / (uid + ".json")
        if corpus.digest(local_path.read_bytes()) != seal["predictionSeals"]["local"][uid]:
            raise ValueError("Drawing differs from the judged output")
        final = json.loads(local_path.read_text())["lines"]
        im = image(row)
        original = support.predict(im, shell, row["g"], raw["lines"], raw["attachments"], card)
        paths, _ = seams.pool(im, shell, row["g"], original, raw["attachments"], card)
        matched, used = set(), set()
        for k in support.KINDS:
            target = [i for i, q in enumerate(truth) if q["kind"] == k]
            proposed = [q for q in final if q["kind"] == k]
            pairs = line_match_pairs(
                [(truth[i]["points"] * row["g"]).tolist() for i in target],
                [(np.asarray(q["points"]) * row["g"]).tolist() for q in proposed],
            )
            for i, j in pairs:
                matched.add(target[i])
                used.add(key(proposed[j]["points"]))
        missing = [i for i in range(len(truth)) if i not in matched]
        by_geom = {key(q["points"]): q["kind"] for q in final}
        pool = {key(p): p for p in paths if key(p) not in used}
        options = list(pool.values())
        pairs = line_match_pairs(
            [(truth[i]["points"] * row["g"]).tolist() for i in missing],
            [(p * row["g"]).tolist() for p in options],
        )
        category = {
            missing[i]: (
                "drawn with different type" if key(options[j]) in by_geom else "candidate skipped"
            )
            for i, j in pairs
        }
        for i in missing:
            findings.append(
                dict(
                    id=uid,
                    mark=i,
                    kind=truth[i]["kind"],
                    reason=category.get(i, "no remaining matching candidate"),
                )
            )
        examples[uid] = (im, raw["lines"], final, truth)
    corpus.save(
        corpus.REPORT / "miss-audit.json",
        dict(
            counts=dict(Counter(q["reason"] for q in findings)),
            byKind={
                k: dict(Counter(q["reason"] for q in findings if q["kind"] == k))
                for k in support.KINDS
            },
            records=findings,
        ),
    )
    figure(examples)


def figure(examples):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as effects
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    cases = [
        ("267b0570989eeeb5", "Unit 4, 29 Cambridge Road", "Complete human drawing"),
        ("4fa078ff5ac6a8d4", "7 Greenville Street", "Partial human drawing"),
    ]
    colours = dict(ridge="#ffdc61", hip="#55e6e5", valley="#f196ff")
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 7.4), facecolor="#faf8f2")
    fig.subplots_adjust(left=0.025, right=0.99, bottom=0.088, top=0.87, wspace=0.045, hspace=0.28)
    for r, (uid, title, note) in enumerate(cases):
        im, before, after, human = examples[uid]
        for j, (ax, lines) in enumerate(zip(axes[r], [[], before, after, human], strict=True)):
            ax.imshow(im)
            ax.set_axis_off()
            for line in lines:
                a = np.asarray(line["points"])
                ax.plot(
                    a[:, 0],
                    a[:, 1],
                    color=colours[line["kind"]],
                    linewidth=1.18,
                    path_effects=[effects.withStroke(linewidth=2.04, foreground="#24272a")],
                )
            if r == 0 and j in (1, 2):
                kept = {q["id"] for q in after}
                for removed in (q for q in before if q["id"] not in kept):
                    midpoint = np.asarray(removed["points"]).mean(axis=0)
                    ax.add_patch(
                        Circle(
                            midpoint,
                            13,
                            fill=False,
                            linewidth=1.15,
                            edgecolor="white",
                            linestyle="dotted",
                        )
                    )
            if j == 0:
                ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=5)
            else:
                ax.set_title(
                    ["", "Swiss baseline", "Local model", note][j], fontsize=10, loc="left", pad=5
                )
    fig.text(
        0.028,
        0.957,
        "Roof lines on archived Vicmap imagery",
        fontsize=20,
        fontweight="bold",
        color="#21362f",
    )
    fig.text(
        0.029,
        0.91,
        "Both models receive the same roof outline. Human marks are shown in the right column.",
        fontsize=11,
        color="#344a44",
    )
    fig.legend(
        [Line2D([], [], color=c, linewidth=3) for c in colours.values()],
        ["Ridge", "Hip", "Valley"],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(corpus.REPORT / "comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def annotation_queue():
    """Pick diverse training addresses for new human fold supervision, away from the scored roofs."""
    rows = {
        r["pfi"]: r
        for r in corpus.records(corpus.REPORT / "corpus.jsonl")
        if r["scope"] == "unlabelled-address"
    }
    available = []
    for pair in corpus.records(corpus.REPORT / "address-drawings.jsonl"):
        if pair["split"] != "train" or "before" not in pair:
            continue
        row = rows[pair["pfi"]]
        roof = Polygon(row["rings"][0], row["rings"][1:])
        before = {(q["kind"], key(q["points"])) for q in pair["before"]}
        after = {(q["kind"], key(q["points"])) for q in pair["after"]}
        area = roof.area * row["g"] ** 2
        corners = len(roof.simplify(0.32 / row["g"]).exterior.coords) - 1
        available.append(
            dict(
                row=row,
                change=len(before ^ after),
                density=len(after) / area,
                turns=corners,
                sparse=area / (1 + len(after)),
            )
        )
    cells = set()
    output = []
    for signal, title in (
        ("change", "The two drawings differ"),
        ("sparse", "Few drawn lines for the roof area"),
        ("density", "Many drawn lines for the roof area"),
        ("turns", "Several changes in eave direction"),
    ):
        count = 0
        for opt in sorted(available, key=lambda v: (-v[signal], v["row"]["pfi"])):
            row = opt["row"]
            if row["cell"] in cells or (signal == "change" and not opt[signal]):
                continue
            cells.add(row["cell"])
            output.append(
                [
                    row["address"],
                    row["pfi"],
                    title,
                    str((corpus.WORK / "chips" / (row["id"] + ".png")).resolve()),
                    row["chipSha256"],
                    "https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item="
                    + row["item"],
                ]
            )
            count += 1
            if count == 2:
                break
    with (corpus.REPORT / "training-review-queue.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "address",
                "pfi",
                "reason",
                "blind Vicmap image",
                "image sha256",
                "existing Fieldwork item",
            ]
        )
        writer.writerows(output)


if __name__ == "__main__":
    audit()
    if (corpus.REPORT / "address-drawings.jsonl").is_file():
        annotation_queue()

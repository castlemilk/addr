"""Render the two source-aerial comparisons and summarize both tiers of the frozen study."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .. import evaluate_valleys as signed
from . import evaluate_aerial_valleys as study

TARGETS = {"house-25822": "7 Greenville Street", "house-30286": "29 Cambridge Road"}


def scene_url(scene, obj):
    return f"http://127.0.0.1:3008/scenes?scene={scene}&object={obj}&layer=model&valleys=aerial&frame=all&lots=all&status=all"


def figure(dataset=study):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.9))
    fig.patch.set_facecolor("#102024")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.843, bottom=0.115, wspace=0.022, hspace=0.26)
    fg = "#f2f1e8"

    def write(x, y, s, **kw):
        fig.text(x, y, s, ha="left", va="center", color=fg, **kw)

    write(0.025, 0.957, "Mooroolbark  /  Roof valleys", fontsize=22, weight="bold")
    write(0.025, 0.925, "Original aerials at the same scale across each row", fontsize=11)
    versions = dataset.VERSIONS
    for _, scene, obj, marks, _, photo in signed.human_cases(Path("data")):
        if scene["id"] not in TARGETS:
            continue
        i = list(TARGETS).index(scene["id"])
        r = dataset.drawings()["human", "Mooroolbark", obj["id"]]
        truth = [p for kind, p in marks if kind == "valley"]
        transform, g = study.scenes.grid(scene)
        targets = [np.c_[p, [1, 1]] @ transform for p in truth]
        poly = np.asarray(obj["ring"])
        centre = (poly.min(0) + poly.max(0)) / 2
        box = np.ptp(poly, axis=0) + 18
        height = max(box[1], box[0] / 1.62)
        dims = np.array([height * 1.62, height])
        left, top = np.floor(centre - dims / 2).astype(int)
        right, bottom = np.ceil(centre + dims / 2).astype(int)
        crop = photo.crop((left, top, right, bottom))
        columns = [("Human edit", targets, list(range(len(truth))))]
        for v in versions:
            raw = [x for x in r["versions"][v]["automatic"]["lines"] if x["kind"] == "valley"]
            metric = signed.valleys(raw, scene["pixel_to_meters"])
            hits = {j for _, j in signed.line_match_pairs(truth, metric)}
            covered = signed.coverage(truth, metric)["human"]["matchedM"]
            columns.append(
                (
                    f"{v}   {len(hits)}/{len(truth)} matched  ·  {covered:.2f} m",
                    [x["points"] for x in raw],
                    hits,
                )
            )
        for j, (label, lines, hits) in enumerate(columns):
            ax = axes[i, j]
            ax.imshow(crop, extent=(left, right, bottom, top), interpolation="nearest")
            ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
            ax.set_axis_off()
            for k, p in enumerate(lines):
                p = np.array(p)
                shade = "#ffd665" if j == 0 else "#43fff2" if k in hits else "#ff9b8e"
                style = "-" if j == 0 or k in hits else (0, (2.2, 2))
                ax.plot(*p.T, color="#1b2425", linewidth=3.9, alpha=0.85, solid_capstyle="round")
                ax.plot(*p.T, color=shade, linewidth=2, linestyle=style, solid_capstyle="round")
                if j == 0 and np.linalg.norm(p[1] - p[0]) * g < g:
                    ax.scatter(
                        *np.mean(p, axis=0),
                        s=65,
                        facecolors="none",
                        edgecolors=shade,
                        linewidths=1.3,
                    )
            ax.set_title(label, color=fg, fontsize=11, pad=6, loc="left")
        pos = axes[i, 0].get_position()
        write(0.025, pos.y1 + 0.048, TARGETS[scene["id"]], fontsize=15, weight="bold")
    write(
        0.025,
        0.065,
        "Gold   human mark        Turquoise   matched valley        Dashed coral   prediction awaiting confirmation",
        fontsize=11,
    )
    write(
        0.025,
        0.032,
        "The ring marks the 11 cm Cambridge connector. Each original aerial pixel spans about 13 cm.",
        fontsize=10,
    )
    fig.savefig(dataset.OUT / "mooroolbark-valleys.png", dpi=125, facecolor=fig.get_facecolor())
    plt.close(fig)


def comparison(group, tier):
    a, b = group[tier].values()
    return (
        f"{a['missed']} → {b['missed']} | {a['false']} → {b['false']} | "
        f"{a['coverageM']:.2f} → {b['coverageM']:.2f} of {a['referenceM']:.2f} | "
        f"{a['unresolved']} → {b['unresolved']}"
    )


def report(dataset=study):
    final = dataset is not study
    version = dataset.VERSIONS[-1]
    result = study.read(dataset.RESULTS)
    if (
        result["seal"] != study.digest(dataset.SEAL)
        or result["perRoof"] != study.digest(dataset.PER_ROOF)
        or result["flight"] != study.digest(dataset.panel.LATE)
        or result["references"] != study.digest(dataset.REFERENCES)
    ):
        raise ValueError("The scored drawings or their independent references changed")
    figure(dataset)
    groups = result["groups"]
    branches = [
        r for r in study.saved(dataset.PER_ROOF) if r["panel"] == "human" and r["scene"] in TARGETS
    ]
    fit = study.read(study.fit.FIT)
    rows = [(TARGETS[r["scene"]], r["scene"] + "/" + r["id"]) for r in branches]
    rows.extend(
        (k, k)
        for k in (
            "Mooroolbark",
            "Bern",
            "Christchurch",
            "First Christchurch panel",
            "Earlier 323",
            "Fresh Christchurch",
            "All holdouts",
        )
        if k in groups
    )
    md = [
        f"# Mooroolbark aerial valley model {version}",
        "",
        "Both models received the same original aerial and machine footprint. "
        "The three returning seams at Greenville can now enter the automatic drawing when separate image evidence supports their length. "
        "At Cambridge, the model scores branches together when they share a physically plausible inland junction. It moves or adds both branches together.",
        "",
        "![Original signed comparisons](mooroolbark-valleys.png)",
        "",
    ]
    if final:
        md.extend(
            [
                "The final review drawing keeps the supported branches visible at both Cambridge junctions. "
                "The optional ridge now meets them. Competing review traces can be inspected separately in the scene viewer. "
                "At 24 Cambridge Road the revised length safeguard keeps 4.34 m of the marked valley covered in the automatic drawing.",
                "",
            ]
        )
    for tier, title in (
        ("automatic", "Automatic drawing"),
        ("review", "Drawing with additional review suggestions"),
    ):
        md.extend(
            [
                "## " + title,
                "",
                "| Roof set | Roofs | Missed valleys | Confirmed false valleys | Marked length covered (m) | Unresolved predictions |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        md.extend(
            f"| {name} | {groups[key]['roofs']} | {comparison(groups[key], tier)} |"
            for name, key in rows
        )
        md.append("")
    md.extend(["## Where the recovered lines land", ""])
    for r in branches:
        name = TARGETS[r["scene"]]
        link = scene_url(r["scene"], r["id"])
        md.extend(
            [
                f"### [{name} in the scene viewer]({link})",
                "",
                f"| Signed branch | Marked length | v28.1 covered | {version} covered | {version} matched |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for b in r["branches"]:
            a, z = (b["automatic"][v] for v in dataset.VERSIONS)
            note = (
                "subpixel connector" if b["subpixel"] else "yes" if z["matched"] else "needs review"
            )
            length = f"{b['lengthM'] * 100:.1f} cm" if b["subpixel"] else f"{b['lengthM']:.2f} m"
            md.append(
                f"| {b['index'] + 1} | {length} | {a['coverageM']:.2f} m | {z['coverageM']:.2f} m | {note} |"
            )
        md.append("")
    md.extend(
        [
            "## Reading the comparison",
            "",
            f"The classifier used {len(fit['trainIds']):,} regional training roofs, {fit['positives']:,} positive candidate examples and {fit['negatives']:,} negative examples. "
            f"Selection cutoffs were chosen on {len(fit['validationIds']):,} roofs from different tiles. Greenville and Cambridge guided the design of the candidate geometry. Both are development comparisons.",
            "",
            "The regional holdout uses 179 Bern roofs with surveyed roof faces and 90 Christchurch roofs with height-supported references. "
            "The first Christchurch panel reserves 18 rectangular, 18 offset and 18 re-entrant roofs in new areas. "
            "The initial drawings on those 54 roofs were frozen before their verification heights were retrieved. "
            + (
                "For v29.1 the first 323 roofs were replayed, then the revised drawings were frozen on 48 more roofs from 27 further tiles before accessing their verification heights. The fresh panel contains 16 roofs per shape group."
                if final
                else "Every roof in both rosters is counted."
            ),
            "",
            "A one-to-one valley match allows 0.50 m of separation and 10° of angular difference. At least half of each line must overlap. "
            "Length covered is the union of marked valley length supported by the drawing, so overlapping strokes earn credit once. "
            "Bern has complete surveyed valley labels. On partial surveys, independently supported additional valleys are recorded separately in the per-roof data.",
            "",
            "Only one of the six Mooroolbark edits marks the whole drawing as checked. Elsewhere, unmatched lines count as confirmed false only when the human marked a different fold type in that location. "
            "Two unmatched Cambridge lines remain open for human review. The 11 cm connector is still included in the miss count.",
            "",
            "[Per-roof measurements](per-roof.csv) · [Model and benchmark totals](results.json) · [Frozen inputs and drawings](drawing-seal.json)",
            "",
        ]
    )
    if final:
        audit = study.read(dataset.OUT / "remaining-misses.json")
        if audit["results"] != study.digest(dataset.RESULTS):
            raise ValueError("Candidate audit belongs to a different evaluation")
        aggregate = groups["All holdouts"]["automatic"]
        fresh = groups["Fresh Christchurch"]["review"]
        local, held = (audit["groups"][name] for name in ("Mooroolbark", "All holdouts"))
        md.extend(
            [
                "## Remaining failure modes",
                "",
                f"Of the {held['missed']} missed surveyed valleys, {held['withoutCandidate']} had no candidate close enough in direction and position. "
                f"The other {held['withCandidate']} reached selection. On the Mooroolbark human edits, the corresponding counts were {local['withoutCandidate']} and {local['withCandidate']}.",
                "",
                f"Across all 371 held-out roofs, automatic coverage increased by {aggregate[version]['coverageM'] - aggregate['v28.1']['coverageM']:.2f} m. "
                f"The fresh 48 had the same automatic drawing. The lower-confidence review drawing covered {fresh['v28.1']['coverageM'] - fresh[version]['coverageM']:.2f} m less on that panel. "
                "The model remains available as an explicit choice in the scene viewer.",
                "",
                f"The geometry audit found {len(audit['newAutomaticCrossingsOrDuplicates'])} newly introduced duplicate or crossing pairs in the automatic drawings across all {groups['All holdouts']['roofs'] + groups['Mooroolbark']['roofs']} roofs.",
                "",
                "At the western end of 29 Cambridge, a second close line needs confirmation. So does the short isolated stroke near the central junction. "
                "The ring in the comparison image identifies the separate, subpixel connector.",
                "",
                "[Candidate audit by roof and marked branch](remaining-misses.json)",
                "",
            ]
        )
    (dataset.OUT / "README.md").write_text("\n".join(md))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", action="store_true")
    if parser.parse_args().confirmation:
        from . import confirm_aerial_valleys

        report(confirm_aerial_valleys)
    else:
        report()

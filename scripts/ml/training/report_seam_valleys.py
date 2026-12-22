"""Write the paired roof measurements, original-image examples and the branch review record."""

import argparse
import csv
from pathlib import Path
from urllib.parse import urlencode

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import confirm_seam_valleys as corrected
from . import evaluate_seam_valleys as study

OUT = study.OUT
GROUPS = ("Mooroolbark", "Historical 371", "Fresh Bern", "Fresh Christchurch", "Fresh held-out")


def name(row):
    title = study.read(Path("data/scenes") / row["scene"] / "latest.json")["title"].split(",")[0]
    if title.startswith("Mooroolbark ·"):
        return "Shared aerial, building " + row["id"][:8]
    return title.title().replace("Unit Unit ", "Unit ").replace("Unit 4 29", "Unit 4, 29")


def url(row):
    return "http://127.0.0.1:3008/scenes?" + urlencode(
        dict(
            scene=row["scene"],
            object=row["id"],
            layer="model",
            valleys="seams",
            frame="all",
            lots="all",
            status="all",
        )
    )


def draw_examples(example_rows, source=study, tier="automatic"):
    fig, axes = plt.subplots(
        len(example_rows), 3, figsize=(12, 3.35 * len(example_rows) + 0.8), squeeze=False
    )
    fig.patch.set_facecolor("#122629")
    fg = "#f3f3eb"
    fig.subplots_adjust(left=0.026, right=0.984, top=0.86, bottom=0.08, hspace=0.48, wspace=0.035)
    fig.text(
        0.026,
        0.96,
        "Roof valleys on the original aerials"
        if tier == "automatic"
        else "Four recovered valleys in the review drawing",
        color=fg,
        fontsize=19,
        va="center",
        weight="bold",
    )
    for i, (name, key, im, roof, g, refs) in enumerate(example_rows):
        rec = source.drawings()[key]
        metric = (np.asarray(refs) * g).tolist()
        panels = [("Reference", refs, set(range(len(refs))))]
        for version in source.VERSIONS:
            q = [
                line["points"]
                for line in rec["versions"][version][tier]["lines"]
                if line["kind"] == "valley"
            ]
            proposal = (np.array(q) * g).tolist()
            paired = {j for _, j in study.cases.human.line_match_pairs(metric, proposal)}
            covered = study.cases.human.coverage(metric, proposal)["human"]["matchedM"]
            panels.append(
                (f"{version}   {len(paired)}/{len(refs)} matched   ·   {covered:.1f} m", q, paired)
            )
        left, top, right, bottom = roof.bounds
        mid = np.array([(left + right) / 2, (top + bottom) / 2])
        height = max(bottom - top, (right - left) / 1.5) + max(9, 2 / g)
        dims = np.array([1.5, 1]) * height
        x, y = np.floor(mid - dims / 2).astype(int)
        xx, yy = np.ceil(mid + dims / 2).astype(int)
        crop = im.crop((x, y, xx, yy))
        for j, (head, points, hits) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(crop, extent=(x, xx, yy, y), interpolation="nearest")
            ax.set(xlim=(x, xx), ylim=(yy, y), aspect="equal")
            ax.set_axis_off()
            for n, p in enumerate(points):
                good = n in hits
                color = "#ffe077" if j == 0 else "#50ffde" if good else "#ffa49c"
                ax.plot(*np.array(p).T, color="#101a23", lw=3.7, solid_capstyle="round", alpha=0.82)
                ax.plot(
                    *np.array(p).T,
                    color=color,
                    lw=2,
                    ls="-" if j == 0 or good else (0, (2, 2)),
                    solid_capstyle="round",
                )
            ax.set_title(head, color=fg, fontsize=10, loc="left", pad=4)
        fig.text(
            0.026, axes[i, 0].get_position().y1 + 0.042, name, color=fg, fontsize=12, weight="bold"
        )
    fig.text(
        0.026,
        0.032,
        "Gold = reference     •     Green = one-to-one match     •     Dashed coral = unmatched prediction",
        color=fg,
        fontsize=10,
    )
    filename = "valley-comparison.png" if tier == "automatic" else "review-valleys.png"
    fig.savefig(source.OUT / filename, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


def examples(local, branches, dataset=study):
    metrics = {r["id"]: r for r in local}

    def change(key):
        a, b = (metrics[key[2]]["measurements"]["automatic"][v] for v in dataset.VERSIONS)
        return (a["missed"] - b["missed"], b["coverageM"] - a["coverageM"])

    candidates = list(study.cases.local())
    target = max(candidates, key=lambda row: (change(row[0]), row[0][2] == "4fa078ff5ac6a8d4"))
    k, im, r, g, ref, _ = target
    rows = [(name(metrics[k[2]]) + " · human edit", k, im, r, g, ref)]
    chosen = []
    for cat in ("absent", "skipped"):
        possible = [
            r
            for r in branches
            if r["panel"] != "human"
            and r["oldGroup"] == cat
            and r["matched"] == "True"
            and r["roof"] not in chosen
        ]
        if possible:
            best = max(possible, key=lambda r: float(r["afterM"]) - float(r["beforeM"]))
            chosen.append(best["roof"])
    still_missing = [
        r
        for r in branches
        if r["region"] == "Bern"
        and r["oldGroup"] == "absent"
        and int(r["newCandidates"]) == 0
        and r["roof"] not in chosen
    ]
    if still_missing:
        chosen.append(max(still_missing, key=lambda r: float(r["referenceM"]))["roof"])

    def survey_example(uid):
        pick = next(v for v in branches if v["roof"] == uid)
        if pick["panel"] == "regional":
            rec = study.drawings()["regional", pick["region"], uid]
            tile = next(j for j in study.cases.fit.old.jobs("test") if j[0] == rec["tile"])
            source = next(
                row for row in study.cases.regional(tile, only_misses=True) if row[0][2] == uid
            )
        else:
            source = study.cases.old_panel(uid)
        k, im, r, g, ref, _ = source
        return (f"{k[1]} {uid[:12].rstrip('-')} · survey check", k, im, r, g, ref)

    rows.extend(survey_example(uid) for uid in chosen)
    optional = list(
        dict.fromkeys(
            r["roof"]
            for r in branches
            if r["panel"] != "human"
            and r["oldGroup"] == "absent"
            and r["reviewBefore"] == "False"
            and r["reviewAfter"] == "True"
        )
    )
    if optional:
        draw_examples([survey_example(uid) for uid in optional], dataset, "review")
    draw_examples(rows, dataset)


def run(confirmation=False):
    source = corrected if confirmation else study
    out = source.OUT
    version = source.VERSIONS[-1]
    results = study.read(out / "results.json")
    audit = study.read(out / "branch-recheck.json")
    if audit["metrics"] != study.digest(out / "results.json") or any(
        results[k] != study.digest(p)
        for k, p in (
            ("seal", source.SEAL),
            ("references", source.REFERENCES),
            ("perRoof", source.PER_ROOF),
        )
    ):
        raise ValueError("Unsealed score or branch audit")
    groups = results["groups"]
    local = [r for r in study.saved(source.PER_ROOF) if r["panel"] == "human"]
    with (out / "branch-recheck.csv").open() as f:
        branches = list(csv.DictReader(f))
    examples(local, branches, source)
    fitted, paired, calibrated = (
        study.read(study.OUT / p) for p in ("fit.json", "pair-fit.json", "calibration.json")
    )
    md = [
        f"# Valley seams {version} compared with v29.1",
        "",
        "Both models received the same original aerial and roof outline. The new model scores photographed creases as possible valleys, including lines ending inside dormers. A second model compares alternate placements of the same crease. It preserves shared junctions and checks for crossings before updating a line.",
        "",
        "![Original aerials, human or survey reference and paired automatic drawings](valley-comparison.png)",
        "",
    ]
    summary_groups = list(GROUPS)
    if confirmation:
        changes = study.read(out / "guard-check.json")["changedDrawings"]
        fresh_changes = {
            c["id"] for records in changes.values() for c in records if c["panel"] == "fresh"
        }
        auto, review = (len(changes[k]) for k in ("automatic", "review"))
        a, b = (groups["All 312"]["automatic"][v] for v in source.VERSIONS)
        md[2:2] = [
            f"On 312 held-out roofs, the automatic drawing reduced misses from {a['missed']} to {b['missed']} and confirmed false valleys from {a['false']} to {b['false']}. Marked length covered increased by {b['coverageM'] - a['coverageM']:.2f} m out of {b['referenceM']:.2f} m.",
            "",
        ]
        md += [
            f"The v30.1 duplicate check tests both line orders. Across the first 665 roofs it rejected extra lines in {auto} automatic drawing and {review} review drawings. Both layers reproduced the original frozen drawings on {288 - len(fresh_changes)} of the first 288 fresh roofs. We then froze v29.1 and v30.1 on 24 additional Christchurch roofs before opening their laser flight. [First blind evaluation](../README.md)",
            "",
            f"Across all 689 roofs the automatic drawing repositioned {audit['geometry']['automatic']['replace']} existing valleys, withdrew {audit['geometry']['automatic']['withdraw']} and accepted {audit['geometry']['automatic']['add']} standalone additions. The final geometry check found {audit['geometry']['automatic']['newConflicts']} newly introduced crossings or duplicate spans.",
            "",
        ]
        summary_groups += ["Additional fresh Christchurch", "All 312"]
    summaries = [(k, k) for k in summary_groups]
    summaries += [(f"[{name(r)}]({url(r)})", r["scene"] + "/" + r["id"]) for r in local]
    for t, title in (
        ("automatic", "Automatic drawing"),
        ("review", "Drawing with review suggestions"),
    ):
        md += [
            "## " + title,
            "",
            "| Roof set | Roofs | Marked valleys | Missed | Confirmed false | Marked length covered | Unverified extras |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for label, key in summaries:
            a, b = (groups[key][t][v] for v in source.VERSIONS)
            values = [f"{a[k]} → {b[k]}" for k in ("missed", "false")]
            md.append(
                f"| {label} | {groups[key]['roofs']} | {b['marked']} | {values[0]} | {values[1]} | {a['coverageM']:.2f} → {b['coverageM']:.2f} / {b['referenceM']:.2f} m | {a['unresolved']} → {b['unresolved']} |"
            )
        md.append("")
    md += [
        "## Survey checks on additional automatic predictions",
        "",
        "| Roof set | Additional valleys supported by the survey | Duplicate predictions |",
        "|---|---:|---:|",
    ]
    for key in ("Historical 371", "Fresh Bern", "Fresh Christchurch", "Fresh held-out"):
        a, b = (groups[key]["automatic"][v] for v in source.VERSIONS)
        md.append(
            f"| {key} | {a['supportedOther']} → {b['supportedOther']} | {a['duplicates']} → {b['duplicates']} |"
        )
    md += [
        "",
        "## The 38 earlier missed branches",
        "",
        "| Earlier failure | Original marks | Matching proposal in v30 | Matched in the automatic drawing | Matched with review suggestions, v29.1 → v30 |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, title in (
        ("absent", "No candidate in v29.1"),
        ("skipped", "Candidate skipped in v29.1"),
    ):
        a = audit["original"][kind]
        md.append(
            f"| {title} | {a['original']} | {a['candidates']} | {a['matched']} | {a['reviewBefore']} → {a['reviewAfter']} |"
        )
    md += [
        "",
        "![Original aerials with the four recovered branches in review](review-valleys.png)",
        "",
        "### The eight skipped proposals",
        "",
        "| Roof | Mark | New matching candidates | Automatic result | With review suggestions |",
        "|---|---:|---:|---|---|",
    ]
    for r in branches:
        if r["panel"] == "human" or r["oldGroup"] != "skipped":
            continue
        status = "Matched" if r["reviewAfter"] == "True" else "Missed"
        md.append(
            f"| {r['region']} {r['roof']} | {r['mark']} | {r['newCandidates']} | {r['reason']} | {status} |"
        )
    collisions = [
        r
        for r in branches
        if r["oldGroup"] == "skipped" and r["panel"] != "human" and r["sharedWithMark"]
    ]
    if collisions:
        md += [
            "",
            "### Reference marks sharing one automatic prediction",
            "",
            "Offsets measure perpendicular separation between the surveyed lines at their centres. Overlap is measured along the shorter line. All marks keep their original one-to-one scoring.",
            "",
            "| Roof | Marks | Centre offset | Angle | Shorter line overlapping |",
            "|---|---|---:|---:|---:|",
        ]
        for r in collisions:
            md.append(
                f"| {r['roof']} | {r['mark']} and {r['sharedWithMark']} | {float(r['referenceOffsetM']):.3f} m | {float(r['referenceAngleDeg']):.2f}° | {100 * float(r['shorterReferenceOverlap']):.1f}% |"
            )
    absent = [
        r
        for r in branches
        if r["panel"] != "human" and r["oldGroup"] == "absent" and int(r["newCandidates"]) == 0
    ]
    if absent:
        md += [
            "",
            "### Earlier branches still without a candidate",
            "",
            "| Roof | Mark | Surveyed length |",
            "|---|---:|---:|",
        ]
        md.extend(
            f"| {r['region']} {r['roof']} | {r['mark']} | {float(r['referenceM']):.2f} m |"
            for r in absent
        )
    md += [
        "",
        f"The final automatic drawing retained {groups['Historical 371']['automatic']['v29.1']['marked'] - groups['Historical 371']['automatic']['v29.1']['missed'] - audit['previousMatchesLost']} of the {groups['Historical 371']['automatic']['v29.1']['marked'] - groups['Historical 371']['automatic']['v29.1']['missed']} previously matched marks on those 371 roofs. The branch record gives the candidate sources, highest score, remaining obstacle and metres covered for each old miss. A candidate can fit more than one reference. The final drawing can earn only one match per line. [Branch record](branch-recheck.csv)",
        "",
        "## Training and scoring",
        "",
        f"The two models used {len(fitted['training']):,} training roofs. The first used {fitted['fitted']:,} training examples drawn from {fitted['known']:,} labelled candidates. The second used {paired['pairs']:,} comparisons between alternative placements. The cutoffs were selected on {len(calibrated['validationIds'])} other roofs. The six Mooroolbark roofs and 371 earlier evaluation roofs informed the diagnosis and are reported as replays.",
        "",
        "The untouched confirmation set contains 216 Bern roofs selected by hashed building ID on three new image tiles, and 72 Christchurch roofs spread evenly across rectangular, offset and re-entrant footprints. Both drawings were sealed on all 288 roofs before scoring. Bern uses independent 3D face intersections. Christchurch uses aerial seams checked against a later laser flight. The reference search there shares an image-edge detector with the model and can omit less visible valleys. Unverified extra lines are reported separately.",
        "",
        "Each marked valley can match one drawing within 0.50 m and 10° when at least half of both lines overlap. Length coverage counts each supported metre once. Only one Mooroolbark edit covers the entire drawing. On the other five, an unmatched prediction counts as confirmed false when it matches a human-marked ridge or hip.",
        "",
        "[Per-roof measurements](per-roof.csv) · [Aggregate results](results.json) · [Frozen drawings](drawing-seal.json) · [Complete branch audit](branch-recheck.json)",
    ]
    body = (
        "\n".join(md)
        .replace("in v30 |", f"in {version} |")
        .replace("by v30.", f"by {version}.")
        .replace(" → v30 |", f" → {version} |")
    )
    (out / "README.md").write_text(body + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--confirmation", action="store_true")
    run(cli.parse_args().confirmation)

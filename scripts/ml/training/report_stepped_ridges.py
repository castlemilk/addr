"""Compare both visible ridge drawings with their independent length and identity measurements."""

from itertools import combinations

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import shape

from .. import roof_stepped_ridges as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json, atomic_text
from . import evaluate_roof_axes as prior
from . import evaluate_stepped_ridges as evaluation
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .report_fold_consensus import diagram
from .report_roof_axes import overlay

BEFORE, AFTER, REPORT = evaluation.BEFORE, evaluation.AFTER, evaluation.REPORT


def target_rows(rows, card):
    bern = read(prior.REPORT / "length-followup.json")["id"]
    nz = next(
        r["id"]
        for r in read(prior.REPORT / "named-roofs.json")["roofs"]
        if r.get("region") == "Christchurch"
    )
    by = {r["id"]: r for r in rows if r["id"] in (bern, nz)}
    results, pictures = [], []
    for uid, focus, label in [
        (bern, 1, "Bern · two adjoining gables"),
        (nz, 0, "Christchurch · three stepped wings"),
    ]:
        row = by[uid]
        source = prior.stream(row["split"], row["area"])
        sample = next((s for s in source if s[0] == uid), None)
        if sample is None:
            raise ValueError("Named source roof disappeared")
        _, image, roof, g, refs, _, base = sample
        old, new = evaluation.versions(
            image, roof, g, base, model.model.parent.consensus.releases(), prior.release(), card
        )
        old, new = old["reviewCrests"], new["reviewCrests"]
        (edit,) = new["wingRidgeEdits"]
        if new["wingRidgeEdits"] != row["review"]["edits"]:
            raise ValueError("Visible update differs from the scored ledger")
        targets = (np.asarray(refs["ridge"]) * g).tolist()
        lengths = [
            dict(index=i, reference=p, markedM=float(np.linalg.norm(np.diff(targets[i], axis=0))))
            for i, p in enumerate(refs["ridge"])
        ]
        for version, drawing in ((BEFORE, old), (AFTER, new)):
            ridges = [r for r in drawing["lines"] if r["kind"] == "ridge"]
            traces = (np.asarray([r["points"] for r in ridges]) * g).tolist()
            matches = {j: ridges[k]["id"] for j, k in line_match_pairs(targets, traces)}
            for i, ref in enumerate(targets):
                lengths[i][version] = dict(
                    coveredM=coverage([ref], traces)["human"]["matchedM"], matchedBy=matches.get(i)
                )
        note = dict(
            region=row["region"],
            id=uid,
            area=row["area"],
            gsd=g,
            focus=focus,
            references=lengths,
            metrics=row["review"]["ridge"],
            edit=edit,
        )
        results.append(note)
        added = [np.asarray(r["points"]) for r in edit["outputs"]]
        if (
            len(added) != len(targets)
            or any(model.duplicate(p, q, g) for p, q in combinations(added, 2))
            or any(
                not r[AFTER]["matchedBy"] or abs(r[AFTER]["coveredM"] - r["markedM"]) > 0.001
                for r in lengths
            )
        ):
            raise ValueError(
                "Named corrected ridges failed the length, identity or duplicate check"
            )
        branch = lengths[focus]
        caption = f"{label}     ·     {branch[BEFORE]['coveredM']:.2f} m to {branch[AFTER]['coveredM']:.2f} m on the recovered ridge"
        pictures.append(
            (
                caption,
                image,
                roof.exterior.coords,
                [
                    [],
                    overlay(edit["inputs"]),
                    overlay(edit["outputs"]),
                    [("reference", p) for p in refs["ridge"]],
                ],
            )
        )
    diagram(
        REPORT / "ridge-lengths.jpg",
        "Restoring the full ridge on each wing",
        "Each row uses the same aerial and scale in all four panels. Points mark line endpoints.",
        ["Original aerial", "Affected ridges · v18", "Affected ridges · v19", "Reference ridges"],
        pictures,
        "Mint = model ridge     Yellow = measured ridge     ·     Bern © swisstopo     ·     Christchurch © Environment Canterbury / LINZ, CC BY 4.0",
    )
    return results


def change(metrics, field, fmt=","):
    return " → ".join(format(metrics[s][field], fmt) for s in (BEFORE, AFTER))


def chart_row(label, dataset):
    r = dataset["totals"]["review"]["ridge"]
    return (
        f"| {label} | {dataset['roofs']:,} | {change(r, 'coveredM', ',.2f')} | {change(r, 'missed')} "
        f"| {change(r, 'wrong')} | {change(r, 'sameReference')} | {dataset['totals']['review']['changedRoofs']} |"
    )


def confirmation_shapes(rows):
    """Count independent roofs that actually presented the paired-eave problem."""
    root = evaluation.fresh.NZ_ROOT
    by_window = {}
    for row in rows:
        if row["split"] == "christchurch-confirmation":
            by_window.setdefault(row["area"][0], set()).add(row["id"])
    stepped = photographed = inspected = 0
    for key, expected in by_window.items():
        meta = read(root / "windows" / (key + ".json"))
        x, g, _, y, _, _ = meta["transform"]
        features = read(root / "outlines" / (key + ".geojson"))["features"]
        with Image.open(root / "windows" / (key + ".png")) as img:
            for feature in features:
                if str(feature["properties"]["building_id"]) not in expected:
                    continue
                roof = affine_transform(
                    shape(feature["geometry"]), [1 / g, 0, 0, -1 / g, -x / g - 0.5, y / g - 0.5]
                )
                groups = model.eave_groups(roof, g)
                inspected += 1
                if groups:
                    stepped += 1
                    frame = model.model.optical.Aerial(img, roof, g)
                    photographed += int(any(model.observe(frame, group) for group in groups))
    if inspected != sum(len(ids) for ids in by_window.values()):
        raise ValueError("A scored confirmation roof is missing its original outline")
    return inspected, stepped, photographed


def report():
    card, sig = evaluation.release()
    summary = read(REPORT / "held-out.json")
    local = read(REPORT / "mooroolbark.json")
    ledger = REPORT / "held-out-roofs.json.gz"
    if (
        sig != summary["registration"]
        or sig != local["registration"]
        or digest(ledger) != summary["ledger"]
    ):
        raise ValueError("Published release and scored drawings differ")
    rows = saved(ledger)
    inspected, stepped, photographed = confirmation_shapes(rows)
    targets = target_rows(rows, card)
    atomic_json(REPORT / "named-roofs.json", dict(registration=sig, roofs=targets))
    s = summary["sets"]
    a = s["all"]
    r = a["totals"]["review"]["ridge"]
    h = local["human-edits"]["totals"]["review"]
    panels = [
        "# Full ridge length on stepped roof wings",
        "",
        "The Bern survey has two ridges with offset gable ends. A single slanted line crossed the step in v18. The new drawing splits at that step and fits each ridge to its own gables. The Christchurch aerial has a different failure on the middle wing. Two short predictions follow parts of the same seam. The model uses the continuous seam there and preserves the other two ridge matches.",
        "",
        "![Source, earlier ridges, revised ridges and reference on Bern and Christchurch](ridge-lengths.jpg)",
        "",
        "| Roof and branch | Reference length | Covered before | Covered after | Full ridge matched before → after |",
        "|---|---:|---:|---:|---|",
    ]
    names = [["Adjoining gable", "Short gable"], ["Middle wing", "West wing", "East wing"]]
    for roof, labels in zip(targets, names, strict=True):
        for branch, label in zip(roof["references"], labels, strict=True):
            hits = " → ".join("yes" if branch[t]["matchedBy"] else "no" for t in (BEFORE, AFTER))
            panels.append(
                f"| {roof['region']} · {label} | {branch['markedM']:.2f} m | {branch[BEFORE]['coveredM']:.2f} m | {branch[AFTER]['coveredM']:.2f} m | {hits} |"
            )
    panels += [
        "",
        "## Ridge results on the review drawing",
        "",
        "| Roof set | Roofs | Reference length covered (m) | Missed ridges | Confirmed false ridges | Duplicate pairs on one reference | Roofs redrawn |",
        "|---|---:|---:|---:|---:|---:|---:|",
        chart_row("Earlier benchmark (subset)", s["original"]),
        chart_row("Same roofs as v18", s["previous"]),
        chart_row("Bern extension", s["fresh"]),
        chart_row("First Christchurch extension", s["firstChristchurch"]),
        chart_row("Fresh Christchurch confirmation", s["confirmation"]),
        chart_row("All distinct roofs", a),
        "",
        f"Across all roofs the model gained {r['gained']} individual ridge matches and lost {r['lost']}. Per-roof increases totalled {r['extraDuplicatePairs']} additional pairs on the same marked ridge. Of {a['surveyPairs']} separately surveyed close-neighbour pairs, {a['surveyPairs'] - a['surveyLost']} kept their original geometry. Unmatched ridges with insufficient evidence were {change(r, 'unconfirmed')}. [Per-roof results](held-out-roofs.json.gz)",
        "",
        "### Same-roof regional breakdown",
        "",
        "| Region | Roofs | Reference length covered (m) | Missed ridges | Confirmed false ridges | Duplicate pairs on one reference | Roofs redrawn |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[chart_row(region, dataset) for region, dataset in summary["regions"].items()],
        "",
        "### Automatic drawing on all roofs",
        "",
    ]
    automatic = a["totals"]["automatic"]["ridge"]
    panels += [
        f"The automatic tier covered {change(automatic, 'coveredM', ',.2f')} m with {change(automatic, 'missed')} misses, {change(automatic, 'wrong')} confirmed false ridges and {change(automatic, 'sameReference')} duplicate pairs. It gained {automatic['gained']} individual ridge matches and lost {automatic['lost']}.",
        "",
        "## Mooroolbark human edits",
        "",
        f"On six signed roofs the review drawing matched {change(h['ridge'], 'matched')} of {h['ridge'][AFTER]['marked']} marked ridges. Ridge coverage was {change(h['ridge'], 'coveredM', ',.2f')} m, misses were {change(h['ridge'], 'missed')} and confirmed false ridges were {change(h['ridge'], 'wrong')}. Five of these roofs have partial annotations. The twelve previously flagged pairs have aerial evidence only. [Mooroolbark results](mooroolbark.json)",
        "",
        "## What changed and how it was tested",
        "",
        "The detector requires a step on both opposing eaves and a persistent photographed seam on each wing. It splits a ridge crossing two gables, or replaces competing fragments with one optically supported line per wing. The gable method allows a consistent photographic displacement across neighbouring roof slopes. A short oblique return whose two endpoints are visible in the source image defers that roof to its existing drawing.",
        "",
        "An initial version on Christchurch 5164346 traded two short reference matches for two longer matches and lost 2.37 m of coverage. The original aerial supported a short oblique branch beside the long seam. A second version protected the review drawing but still displaced a measured ridge from the automatic drawing. Both now check the full set of candidate branches against the photo before changing a ridge. On this roof both retain their earlier geometry.",
        "",
        "The two named roofs and the Christchurch return were available during development. The Bern and first Christchurch extensions were scored in earlier trials. Eight further 180 m Christchurch windows were registered before the final fit, separated from previously registered imagery by at least 12 m and from one another by at least 400 m. All qualifying roofs were included. The last cohort was scored only after the model was frozen.",
        "",
        f"Of the {inspected} scored roofs in the final Christchurch cohort, {stepped} had steps on opposing eaves that met the geometry check. The source photograph supplied a qualifying seam on every wing for {photographed} of those {stepped} roofs. The model redrew {s['confirmation']['totals']['review']['changedRoofs']} roofs in this cohort.",
        "",
        f"The training roster contained {card['training']['roofs']:,} roofs and calibration used {card['validation']['roofs']:,} separate roofs. Training contributed {card['training']['bySource']['detector']['total']} original detector examples, {card['training']['bySource']['perturbed']['total']} perturbed cases and {card['training']['bySource']['composed']['total']:,} groups composed from measured real roof sections. On the original calibration roofs {card['validation']['eligibleTierDrawings']} native drawings qualified for a change. Evidence for these uncommon roof steps remains limited.",
        "",
        "Length counts every metre of a reference axis within 0.5 m of a suitably aligned prediction. A full match also requires the correct fold type, at most 10° of angle error and at least 50% mutual overlap, with one prediction per reference. Swiss ridge geometry comes from a separate 3D survey. The Christchurch reference uses aerial lines whose roof-fold types are checked against laser heights. Unknown Christchurch labels are counted separately. Duplicate pairs count nearby overlapping predictions attributed to the same reference.",
        "",
        "Bern imagery and 3D geometry © swisstopo. Christchurch imagery © Environment Canterbury, captured by Aerial Surveys and distributed by Toitū Te Whenua LINZ under CC BY 4.0. [Swiss imagery](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10) · [Swiss 3D buildings](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta) · [Christchurch aerials](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
        "",
        "[Named ridge measurements](named-roofs.json) · [Benchmark totals](held-out.json) · [Frozen model weights](../../../scripts/ml/data/fold-model/stepped-wing-ridges-v19.json)",
        "",
    ]
    atomic_text(REPORT / "README.md", "\n".join(panels))
    print("Report", REPORT, flush=True)


if __name__ == "__main__":
    report()

"""Seal shared-edge classifications before opening the local edits and the additional Swiss tiles."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_crease_roles as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import evaluate_supported_roof_joins as parent
from . import fit_roof_crease_roles as fit
from . import report_roof_plane_network as pictures
from .fit_valley_edge_routes import tube_fraction
from .prepare_parallel_folds import compressed, saved
from .report_supported_roof_joins import table

OUT, WORK = fit.OUT, fit.WORK
V, RGB = "v38.2", "v38.2 aerial"
BEFORE = parent.earlier.BEFORE


def modes(area):
    layers = [(parent.AFTER, V)]
    if area in (parent.EXTRA, parent.roster.FRESH):
        layers.append((parent.RGB, RGB))
    return layers


def draw(job):
    area, t = job
    source = parent.WORK / f"paired-{area}-{t}.json.gz"
    previous = saved(source)
    if previous["checkpoint"] != model.DIGEST(model.joined.CARD):
        raise ValueError("Joined source model changed")
    input_rows = {r["id"]: r for r in previous["rows"]}
    out = []
    with parent.inputs(area) as a:
        if a != "human":
            z, cell, ties = parent.roster.surface(a, t)
        for uid, im, roof, g in parent.roster.frames(a, t):
            record = input_rows[uid]
            sig = parent.earlier.old.run.batch.fingerprint(im, roof, g)
            if sig != record["input"]:
                raise ValueError("Expected identical photograph and footprint")
            field = model.joined.plane.field_model.infer(im, roof, g)
            new = dict(panel=area, tile=t, id=uid, g=g, input=sig)
            for prior, version in modes(area):
                graph = {
                    **record[prior],
                    "visibleSeams": record[prior + " seams"],
                    "source": record[prior + " source"],
                }
                surface = (
                    (z, parent.roster.prior.grid_origin(ties[uid], roof, g, cell), cell)
                    if graph["source"] == "registered heights and aerial"
                    else None
                )
                predicted = model.classify(graph, roof, g, field, surface)
                prior_edges = {p["id"]: (p["points"], p["faces"]) for p in model.rows(graph)}
                if predicted["roofFaces"] != graph["roofFaces"] or prior_edges != {
                    p["id"]: (p["points"], p["faces"]) for p in model.rows(predicted)
                }:
                    raise ValueError(
                        "Classifier changed a face or inserted, moved or deleted an edge"
                    )
                new[version] = parent.earlier.old.compact(predicted)
                new[version + " changes"] = predicted["reclassifiedJoins"]
            out.append(new)
    if set(input_rows) != {q["id"] for q in out}:
        raise ValueError("Missing building")
    compressed(
        WORK / f"predicted-{area}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=out)
    )
    print("Classified", area, t, len(out), flush=True)


def seal():
    sources = {r["id"]: r for r in saved(parent.OUT / "drawings.json.gz")}
    records = []
    for area, t in parent.tasks():
        doc = saved(WORK / f"predicted-{area}-{t}.json.gz")
        if doc["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Different crease weights or thresholds")
        for r in doc["rows"]:
            src = sources[r["id"]]
            if src["input"] != r["input"]:
                raise ValueError("Compared scenes differ")
            records.append(r)
    tr = json.loads((OUT / "training.json").read_bytes())
    ids = {r["id"] for r in records}
    if (
        len(records) != len(sources)
        or ids != set(sources)
        or ids & set(tr["trainingIds"] + tr["validationIds"])
    ):
        raise ValueError("Missing, duplicated, or non-independent physical building")
    compressed(OUT / "drawings.json.gz", records)
    atomic_json(
        OUT / "drawing-seal.json",
        dict(
            roofs=len(records),
            parent=model.DIGEST(parent.OUT / "drawing-seal.json"),
            weights=model.DIGEST(model.CARD),
            training=model.DIGEST(OUT / "training.json"),
            drawings=model.DIGEST(OUT / "drawings.json.gz"),
            scoring=model.DIGEST(parent.earlier.__file__),
        ),
    )
    print("Sealed crease classifications on", len(records), "roofs", flush=True)


def grade(job):
    area, t = job
    frozen = {r["id"]: r for r in saved(WORK / f"sealed-{area}-{t}.json.gz")}
    with parent.inputs(area) as a:
        result = parent.earlier.grade((a, t), frozen=frozen, versions=[v for _, v in modes(area)])
    return [{**r, "panel": area} for r in result]


def score(workers):
    spec = json.loads((OUT / "drawing-seal.json").read_bytes())
    for k, p in (
        ("weights", model.CARD),
        ("drawings", OUT / "drawings.json.gz"),
        ("parent", parent.OUT / "drawing-seal.json"),
        ("scoring", parent.earlier.__file__),
    ):
        if spec[k] != model.DIGEST(p):
            raise ValueError(f"Frozen {k} differs")
    tiles = {}
    for r in saved(OUT / "drawings.json.gz"):
        tiles.setdefault((r["panel"], r["tile"]), []).append(r)
    for (area, t), rows in tiles.items():
        compressed(WORK / f"sealed-{area}-{t}.json.gz", rows)
    with ProcessPoolExecutor(workers, initializer=parent.earlier.old.run.train.dev.init) as pool:
        scored = [r for result in pool.map(grade, parent.tasks()) for r in result]
    compressed(OUT / "scores.json.gz", scored)
    before = {r["id"]: r for r in saved(parent.OUT / "scores.json.gz")}
    aggregate = {}
    ledgers = {}
    for a in (*parent.roster.PANELS, parent.EXTRA):
        group = [r for r in scored if r["panel"] == a]
        for prior, v in modes(a):
            ledgers[a, v] = {k: dict(kept=0, gained=0, lost=0) for k in model.KINDS}
            for r in group:
                s = before[r["id"]]
                if s[prior]["faces"] != r[v]["faces"]:
                    raise ValueError("Crease roles changed the scored face partition")
                for k in model.KINDS:
                    b, c = set(s[prior][k]["matches"]), set(r[v][k]["matches"])
                    z = ledgers[a, v][k]
                    z["kept"] += len(b & c)
                    z["gained"] += len(c - b)
                    z["lost"] += len(b - c)
        all_rows = [{**before[r["id"]], **r} for r in group]
        aggregate[a] = dict(
            roofs=len(group),
            **{
                v: parent.earlier.totals(all_rows, v)
                for v in (*parent.versions(a), *(v for _, v in modes(a)))
            },
        )
    atomic_json(OUT / "comparison.json", aggregate)
    atomic_json(
        OUT / "mark-retention.json",
        {area: {v: ledgers[area, v] for _, v in modes(area)} for area in aggregate},
    )
    with (OUT / "per-roof.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "panel",
                "tile",
                "building",
                "version",
                "kind",
                "marked",
                "matched",
                "drawn",
                "missed",
                "false",
                "unconfirmed",
                "full lines",
                "covered metres",
                "marked metres",
            ]
        )
        for r in scored:
            s = {**before[r["id"]], **r}
            for v in (*parent.versions(r["panel"]), *(v for _, v in modes(r["panel"]))):
                for k in (*model.KINDS, "apex", "faces"):
                    d = s[v].get(k, {})
                    w.writerow(
                        [
                            r["panel"],
                            r["tile"],
                            r["id"],
                            v,
                            k,
                            *[
                                d.get(key)
                                for key in (
                                    "marked",
                                    "matched",
                                    "drawn",
                                    "missed",
                                    "contradicted",
                                    "unconfirmed",
                                )
                            ],
                            len(d["whole"]) if "whole" in d else None,
                            d.get("coveredM"),
                            d.get("markedM"),
                        ]
                    )


def reference(area, t):
    with parent.inputs(area) as a:
        yield from parent.earlier.references(a, t)


def partial_joins(truth, remaining, available, g):
    spans = [
        dict(
            mark=i,
            markedPixels=(np.asarray(truth[i]) / g).round(3).tolist(),
            bestSharedEdge=None,
            coveredShare=0.0,
        )
        for i in remaining
    ]
    if not spans or not available:
        return spans
    refs = np.asarray([truth[i] for i in remaining])
    edges = np.asarray([r["points"] for r in available]) * g
    u, v = refs[:, 1] - refs[:, 0], edges[:, 1] - edges[:, 0]
    cos = abs(u @ v.T) / np.maximum(
        1e-8, np.outer(np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1))
    )
    covered = np.where(cos >= np.cos(np.deg2rad(15)), tube_fraction(refs, edges), 0.0)
    for row, fractions in zip(spans, covered, strict=True):
        j = int(fractions.argmax())
        if fractions[j] > 0:
            row.update(
                bestSharedEdge=available[j]["id"], coveredShare=round(float(fractions[j]), 4)
            )
    return spans


def audit_missed_joins(drawings, scores):
    """Can a missed valley be matched by relabelling an existing shared boundary?"""
    by_id = {r["id"]: r for r in scores}
    cases = []
    for area, t in parent.tasks():
        if area not in ("human", parent.EXTRA):
            continue
        for uid, _, _, g, ref, _, _ in reference(area, t):
            graph = drawings[uid]
            truth = (np.asarray(ref["valley"]).reshape(-1, 2, 2) * g).tolist()
            for before, after in modes(area):
                lines = graph[after]["lines"]
                valleys = [p for p in lines if p["kind"] == "valley"]
                assigned = line_match_pairs(
                    truth, [(np.asarray(p["points"]) * g).tolist() for p in valleys]
                )
                matched = {i for i, _ in assigned}
                if sorted(matched) != by_id[uid][after]["valley"]["matches"]:
                    raise ValueError("The diagnostic must start from the official matched valleys")
                missing = sorted(set(range(len(truth))) - matched)
                # Only edges which can actually be relabelled are eligible. Each
                # unmatched mark and each differently typed boundary can be used once.
                already_valley = {p["id"] for p in valleys}
                other = [
                    p
                    for p in graph[before]["lines"] + graph[before + " seams"]
                    if p["id"] not in already_valley
                ]
                pairs = line_match_pairs(
                    [truth[i] for i in missing],
                    [(np.asarray(p["points"]) * g).tolist() for p in other],
                )
                current = {p["id"]: p["kind"] for p in lines}
                used = {valleys[j]["id"] for _, j in assigned} | {other[j]["id"] for _, j in pairs}
                available = [
                    p
                    for p in graph[before]["lines"] + graph[before + " seams"]
                    if p["id"] not in used
                ]
                remaining = sorted(set(missing) - {missing[i] for i, _ in pairs})
                cases.append(
                    dict(
                        panel=area,
                        id=uid,
                        version=after,
                        missed=len(missing),
                        relabellable=[
                            dict(
                                mark=missing[i],
                                edge=other[j]["id"],
                                kind=current.get(other[j]["id"], "unclassified"),
                            )
                            for i, j in pairs
                        ],
                        withoutMatchingAlternative=len(remaining),
                        partialJoins=partial_joins(truth, remaining, available, g),
                    )
                )
    atomic_json(OUT / "missed-join-audit.json", cases)
    return cases


def write_report(scores, checks, misses):
    metrics = json.loads((OUT / "comparison.json").read_bytes())
    training = json.loads((OUT / "training.json").read_bytes())
    panels = [
        ("6 Mooroolbark human edits, aerial", "human", (BEFORE, V)),
        ("96 new Swiss roofs, aerial", parent.EXTRA, (parent.earlier.RGB[0], RGB)),
        ("Same 96 roofs, aerial and heights", parent.EXTRA, (BEFORE, V)),
        ("347 earlier Swiss roofs, aerial", parent.roster.FRESH, (parent.earlier.RGB[0], RGB)),
        ("Same 347 roofs, aerial and heights", parent.roster.FRESH, (BEFORE, V)),
        ("472 earlier diagnostic roofs, aerial and heights", "confirmation", (BEFORE, V)),
        ("521 earlier test roofs, aerial and heights", "fresh", (BEFORE, V)),
        ("178 earlier test roofs, aerial and heights", parent.roster.prior.AREA, (BEFORE, V)),
    ]
    old_height, new_height = (metrics[parent.EXTRA][v] for v in (BEFORE, V))
    old_local, new_local = (metrics["human"][v]["valley"] for v in (BEFORE, V))
    lines = [
        "# Roof faces, ridges, hips and valleys",
        "",
        f"v38.2 is available as an optional scene view. With heights on the {metrics[parent.EXTRA]['roofs']} new roofs, correct faces changed from {old_height['faces']['matched']} to {new_height['faces']['matched']} of {new_height['faces']['marked']}. Ridge length covered changed from {old_height['ridge']['coveredM']:,.1f} to {new_height['ridge']['coveredM']:,.1f} m. On the Mooroolbark edits, the earlier model matched {old_local['matched']} of {old_local['marked']} valleys and v38.2 matched {new_local['matched']}.",
        "",
        "The layout model (v38.1) selects a connected division of each supplied footprint. The new classifier (v38.2) reads the slope along each join and on both sides, the widths of its two faces and the way its ends meet the rest of the roof. It can assign a valley, ridge or hip, or leave the boundary available for review.",
        "",
        f"The layout model trained on 1,133 roofs and 11,330 layouts. The classifier trained on {len(training['trainingIds']):,} of those roofs and {training['sampledBoundaries']:,} boundary examples. Another {len(training['validationIds'])} roofs selected the settings. Both versions froze their drawings on all 1,620 test roofs before either was scored against the 96 new buildings. The new buildings occupy three disjoint tiles on the same Swiss survey sheet. The six Mooroolbark human edits and the earlier Swiss panels are repeat checks.",
        "",
        "![Original aerial, earlier model, new model and reference on the same crop](before-after.jpg)",
        "",
        "The tables compare v37.1 with v38.2 on identical images and footprints. The two Swiss aerial-only rows use the v37 aerial model. Registered heights are available for the separate Swiss height-assisted runs. The reference comes from independently surveyed roof geometry.",
    ]
    for k in ("valley", "ridge", "hip"):
        lines += [
            "",
            "## " + {"valley": "Valleys", "ridge": "Ridges", "hip": "Hips"}[k],
            "",
            *table(metrics, panels, k),
        ]
    lines += [
        "",
        "## Faces and apexes",
        "",
        "The local apex reference uses a junction where a human-drawn ridge meets a hip at an angle. The local edits contain no independently measured summit heights. The Swiss reference uses surveyed roof geometry.",
        "",
        "| Roofs and inputs | Correct faces / reference | Matched apexes / reference | Confirmed false apexes | Drawn folds lacking two supporting faces |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, area, versions in panels:
        a, b = (metrics[area][v] for v in versions)
        lines.append(
            f"| {label} | {a['faces']['matched']} → {b['faces']['matched']} / {b['faces']['marked']} | {a['apex']['matched']} → {b['apex']['matched']} / {b['apex']['marked']} | {a['apex']['contradicted']} → {b['apex']['contradicted']} | {a['structure']['withoutTwoFaces']} → {b['structure']['withoutTwoFaces']} |"
        )
    lines += [
        "",
        "## What the classifier changed",
        "",
        "These rows isolate v38.1 → v38.2. Every shared boundary retained its endpoints and both face owners in the frozen comparison.",
        "",
        "| Roofs and inputs | Valley misses | Confirmed false valleys | Full valleys | Valley length covered |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, area, (_, version) in panels[:5]:
        previous = parent.RGB if version == RGB else parent.AFTER
        a, b = (metrics[area][v]["valley"] for v in (previous, version))
        lines.append(
            f"| {label} | {a['missed']} → {b['missed']} | {a['contradicted']} → {b['contradicted']} | {a['full']} → {b['full']} | {a['coveredM']:.1f} → {b['coveredM']:.1f} m |"
        )
    lines += [
        "",
        "## Where the local drawings still fail",
        "",
        "| Mooroolbark human edit | Matched valleys / marked | Full valleys | Confirmed false | Extra valleys awaiting human verdict | Missed valleys with a differently labelled boundary |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    locations = {r["id"]: r for r in json.loads((OUT / "examples.json").read_bytes())["local"]}
    audit = {(r["id"], r["version"]): r for r in misses}
    for r in scores:
        if r["panel"] != "human":
            continue
        loc = locations[r["id"]]
        a, b = (r[v]["valley"] for v in (BEFORE, V))
        lines.append(
            f"| [{loc['address']}]({loc['viewer']}) | {a['matched']} → {b['matched']} / {b['marked']} | {len(a['whole'])} → {len(b['whole'])} | {a['contradicted']} → {b['contradicted']} | {a['unconfirmed']} → {b['unconfirmed']} | {len(audit[r['id'], V]['relabellable'])} / {b['missed']} |"
        )
    lines += [
        "",
        "## What passed validation",
        "",
        "Each fold type has a separate confidence setting. The 290 calibration roofs determine which changes can go forward.",
        "",
        "| Input | Fold | Matched | Extra | Full |",
        "|---|---|---:|---:|---:|",
    ]
    for mode, calibration in training["calibration"].items():
        for kind, a, b in zip(
            model.KINDS, calibration["before"], calibration["after"], strict=True
        ):
            lines.append(
                f"| {mode.capitalize()} | {kind} | {a[0]:.0f} → {b[0]:.0f} | {a[1]:.0f} → {b[1]:.0f} | {a[2]:.0f} → {b[2]:.0f} |"
            )
    if all(c["policy"]["byKind"]["valley"]["add"] > 1 for c in training["calibration"].values()):
        lines += [
            "",
            "Valley additions from reclassification did not pass calibration in either input mode. The automatic valleys in the final drawing come from the connected layout model.",
        ]
    lines += ["", "## Missing valley branches", ""]
    for label, area, (_, version) in panels[:3]:
        rows = [r for r in misses if (r["panel"], r["version"]) == (area, version)]
        n, m = sum(len(r["relabellable"]) for r in rows), sum(r["missed"] for r in rows)
        partial = sum(j["coveredShare"] >= 0.25 for r in rows for j in r["partialJoins"])
        lines.append(
            f"- {label}. Of {m} missed valleys, {n} had an existing differently labelled or deferred boundary that met the line-matching rule. Of the remaining {m - n}, {partial} had an unused, approximately aligned boundary covering at least a quarter of the marked span within 0.5 m and 15°."
        )
    source = {r["id"]: r for r in scores if r["panel"] == "confirmation"}
    targets = saved(parent.roster.prior.roster.OUT / "diagnosed-branches.json.gz")
    for key, label in (
        ("absent", "with no original candidate"),
        ("skipped", "the earlier selection skipped"),
    ):
        group = [q for q in targets if q["group"] == key]
        pairs = [
            tuple(q["index"] in source[q["roof"]][v]["valley"]["matches"] for v in (BEFORE, V))
            for q in group
        ]
        lines.append(
            f"- Of {len(group)} branches {label}, v37.1 matched {sum(a for a, _ in pairs)} and v38.2 matched {sum(b for _, b in pairs)}. The new model gained {pairs.count((False, True))} matches and lost {pairs.count((True, False))}."
        )
    lines += [
        "",
        f"Of {len(checks)} previously flagged parallel locations, {sum(r[BEFORE] for r in checks)} still contained a false parallel pair in v37.1 and {sum(r[V] for r in checks)} in v38.2. Nearby matched valleys were present at {sum(r[BEFORE + ' nearby matched'] for r in checks)} locations before and {sum(r[V + ' nearby matched'] for r in checks)} afterwards.",
        "",
        "A full line covers at least 90% of both the predicted and marked spans within 0.5 m. Length covered includes partial spans. A correct face has one-to-one overlap of at least 50% with its reference face. A fold passes the two-face check when at least 99% of its length lies within 2.5 cm of both recorded face boundaries. Partial local edits leave some extra lines unconfirmed.",
        "",
        "The original Swiss imagery and survey geometry are © swisstopo. [Source records](../source.json) · [Height sources](../heights.json) · [Training and validation](training.json) · [Frozen drawings](drawing-seal.json) · [Per-roof scores](per-roof.csv) · [All metrics](comparison.json) · [Which marks were gained and lost](mark-retention.json) · [Missed valley audit](missed-join-audit.json)",
    ]
    targets = OUT / "development-valley-targets.json"
    if targets.is_file():
        examples = json.loads(targets.read_bytes())
        if examples["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Training examples belong to a different classifier")
        lines += [
            "",
            "## Training the missing divisions",
            "",
            f"The next training set contains {examples['markedValleys']} surveyed valleys from {examples['buildings']} development buildings. In aerial-only training predictions, {examples['byInput']['aerial'].get('missing_boundary', 0)} marked valleys had no matching shared boundary. Each target gives both endpoints in the original photograph, their distances to the roof outline and the surveyed folds meeting them. The release checks and the calibration buildings are excluded. These in-sample counts describe training examples. [Training targets](development-valley-targets.json.gz) · [Counts by input](development-valley-targets.json)",
        ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def illustrate():
    parent.earlier.old.run.train.dev.init()
    before = {r["id"]: r for r in saved(parent.OUT / "drawings.json.gz")}
    drawings = {r["id"]: {**before[r["id"]], **r} for r in saved(OUT / "drawings.json.gz")}
    prev = {r["id"]: r for r in saved(parent.OUT / "scores.json.gz")}
    scored = [{**prev[r["id"]], **r} for r in saved(OUT / "scores.json.gz")]
    checks = pictures.duplicate_checks(drawings, after=V, destination=OUT)
    pictures.illustrations(
        scored,
        drawings,
        after=V,
        destination=OUT,
        fresh_panel=parent.EXTRA,
        references=reference,
        mode="creaseroles",
    )
    write_report(scored, checks, audit_missed_joins(drawings, scored))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "seal", "score", "illustrate"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.stage == "draw":
        with ProcessPoolExecutor(
            a.workers, initializer=parent.earlier.old.run.train.dev.init
        ) as pool:
            list(pool.map(draw, parent.tasks()))
    elif a.stage == "seal":
        seal()
    elif a.stage == "score":
        score(a.workers)
    else:
        illustrate()

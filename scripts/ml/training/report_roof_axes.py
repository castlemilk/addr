"""Publish source-image comparisons, exact fold identities, and before/after counts."""

import numpy as np
from PIL import Image, ImageDraw

from .. import roof_pair_axes as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json, atomic_text
from ..valley_trace_examples import font
from .evaluate_roof_axes import KINDS, PRIOR, REPORT, checked_versions, release, stream
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .report_fold_consensus import diagram
from .report_valley_network import native


def selected(drawing, ids):
    return [line for line in drawing["lines"] if line["id"] in ids]


def overlay(lines):
    return [(line["kind"], line["points"]) for line in lines]


def span(line, g):
    return float(np.linalg.norm(np.diff(line["points"], axis=0)) * g)


def examples(rows, flagged):
    vig = next(a for a in flagged if a["address"] == "8 Vigano Court")
    original = next(
        a
        for a in read(PRIOR / "flagged-results.json")["roofs"]
        if a["scene"] == vig["scene"] and a["object"] == vig["object"]
    )
    img, ring = native(vig["scene"], vig["object"], vig["source"])
    b, a = (selected(graph, vig["lines"]) for graph in (original["v17.1"], vig["v18"]))
    pics = [
        (
            "8 Vigano Court · ridge between the two hip junctions",
            img,
            ring,
            [[], overlay(b), overlay(a), []],
        )
    ]
    results = [
        dict(
            address=vig["address"],
            before=len(b),
            after=len(a),
            beforeM=[span(line, vig["gsd"]) for line in b],
            afterM=[span(line, vig["gsd"]) for line in a],
            checks="Original aerial only",
            link=vig["openDrawing"],
        )
    ]
    indexed = {q["id"]: q for q in rows}
    active = release()
    previous = model.parent.consensus.releases()
    for t in read(PRIOR / "changed-reference-matches.json")["roofs"]:
        r = indexed[t["id"]]
        for uid, img, roof, g, refs, _clf, base in stream(r["split"], r["area"]):
            if uid != r["id"]:
                continue
            v = checked_versions(img, roof, g, base, previous, active)
            target = refs[t["kind"]][t["referenceIndex"]]
            if not np.allclose(target, t["reference"], rtol=0, atol=1e-7):
                raise ValueError("Diagnostic target changed")
            decision = next(
                d
                for d in r["review"]["decisions"]["v15" if t["status"] == "restored" else "v17.1"]
                if d["keptKind"] == t["kind"]
            )
            ids = {decision["kept"], decision["withdrawn"]}
            old, new = (selected(v[s]["reviewCrests"], ids) for s in ("v17.1", "v18"))

            def hit(lines, g=g, refs=refs, t=t):
                guesses = (np.asarray([line["points"] for line in lines]) * g).tolist()
                return t["referenceIndex"] in {
                    i
                    for i, _ in line_match_pairs(
                        (np.asarray(refs[t["kind"]]) * g).tolist(), guesses
                    )
                }

            if len(new) != 1 or not hit(new):
                raise ValueError("A named regression failed its branch identity check")
            label = r["region"] + " " + uid.removeprefix("ID_").split("-")[0] + " · " + t["kind"]
            pics.append(
                (
                    label,
                    img,
                    roof.exterior.coords,
                    [[], overlay(old), overlay(new), [("reference", target)]],
                )
            )
            results.append(
                dict(
                    id=uid,
                    region=r["region"],
                    kind=t["kind"],
                    referenceIndex=t["referenceIndex"],
                    before=len(old),
                    after=len(new),
                    beforeMatched=hit(old),
                    afterMatched=hit(new),
                    beforeM=[span(line, g) for line in old],
                    afterM=[span(line, g) for line in new],
                    beforeRoofMatches=r["review"][t["kind"]]["v17.1"]["matched"],
                    afterRoofMatches=r["review"][t["kind"]]["v18"]["matched"],
                    beforeLines=old,
                    afterLines=new,
                    reference=target,
                )
            )
            break
    if len(results) != 4:
        raise ValueError("Missing named roof")
    file = REPORT / "single-roof-lines.jpg"
    diagram(
        file,
        "One line per supported roof fold",
        "Same aerial and crop in each column. Dots mark the two ends of each trace.",
        ["Original aerial", "Before · v17.1", "After · v18", "Measured reference"],
        pics,
        "Mint = ridge     Pink dashes = valley     Yellow = reference     ·     Display magnification adds no source detail",
    )
    # A blank target panel would resemble an explicitly negative human label.
    with Image.open(file) as f:
        out = f.convert("RGB")
    pen = ImageDraw.Draw(out)
    x, y = 16 + 3 * (288 + 8), 110 + 24
    pen.rectangle((x, y, x + 287, y + 183), fill="#22312d")
    pen.multiline_text(
        (x + 21, y + 65),
        "Human ridge mark\npending at Vigano Court",
        font=font(17),
        fill="#e4eee7",
        spacing=6,
    )
    out.save(file, quality=95, subsampling=0)
    return results


def length_followup(rows):
    """Locate the largest remaining length shortfall and identify the individual survey axis."""

    def loss(row):
        ridge = row["review"]["ridge"]
        return ridge["v17.1"]["coveredM"] - ridge["v18"]["coveredM"]

    row = max(rows, key=loss)
    if loss(row) <= 0.1:
        return ""
    for uid, img, roof, g, refs, _clf, base in stream(row["split"], row["area"]):
        if uid != row["id"]:
            continue
        v = checked_versions(img, roof, g, base, model.parent.consensus.releases(), release())
        detail = []
        for index, ref in enumerate(refs["ridge"]):
            target = (np.asarray([ref]) * g).tolist()
            item = dict(referenceIndex=index)
            for stage in ("v17.1", "v18"):
                ridges = [
                    line["points"]
                    for line in v[stage]["reviewCrests"]["lines"]
                    if line["kind"] == "ridge"
                ]
                drawn = (np.asarray(ridges) * g).tolist()
                covered = coverage(target, drawn)["human"]
                item[stage] = dict(
                    coveredM=covered["matchedM"],
                    markedM=covered["totalM"],
                    matched=bool(line_match_pairs(target, drawn)),
                )
            detail.append(item)
        atomic_json(
            REPORT / "length-followup.json",
            dict(region=row["region"], id=uid, gsd=g, references=detail),
        )
        worst = max(detail, key=lambda item: item["v17.1"]["coveredM"] - item["v18"]["coveredM"])
        before, after = worst["v17.1"], worst["v18"]
        return (
            f"The largest length loss was on {row['region']} {uid.removeprefix('ID_').split('-')[0]}. "
            f"Coverage of its {before['markedM']:.1f} m ridge fell from {before['coveredM']:.1f} m to {after['coveredM']:.1f} m. "
            "That branch missed the full-line matching threshold in both drawings. It needs a trace along its own roof wing. "
            "[Per-branch length measurements](length-followup.json)"
        )
    raise ValueError("Missing roof in the length audit")


def count(data, st, k, field):
    if k == "all":
        return sum(data[t][st][field] for t in KINDS)
    return data[k][st][field]


def change(data, k, field, fmt=","):
    return " → ".join(format(count(data, s, k, field), fmt) for s in ("v17.1", "v18"))


def report():
    summary = read(REPORT / "held-out.json")
    if summary["registration"] != digest(model.REGISTRATION) or summary["ledger"] != digest(
        REPORT / "held-out-roofs.json.gz"
    ):
        raise ValueError("The measured release changed")
    rows = saved(REPORT / "held-out-roofs.json.gz")
    local = read(REPORT / "flagged-results.json")
    human = read(REPORT / "human-edits.json")
    targets = examples(rows, local["roofs"])
    reg = summary["registration"]
    atomic_json(REPORT / "named-roofs.json", dict(registration=reg, roofs=targets))
    extras = [
        dict(region=r["region"], roof=r["id"], line=k, status=s)
        for r in rows
        if r["split"] not in ("untouched", "final")
        for k, s in r["review"]["extraRidges"].items()
    ]
    atomic_json(REPORT / "previous-extra-ridges.json", dict(registration=reg, ridges=extras))
    sets = summary["sets"]
    old = sets["previous"]["totals"]["review"]
    v = targets[0]
    text = [
        "# Single ridge and valley lines",
        "",
        f"At 8 Vigano Court the review drawing now follows one {v['afterM'][0]:.1f} m ridge between the two end hips. The earlier drawing also showed a {min(v['beforeM']):.1f} m trace offset along the same cap. This address has aerial evidence and awaits a human ridge mark. [Open 8 Vigano Court in Scenes]({v['link']})",
        "",
        "![Original aerial, before, after and measured axis on four roofs](single-roof-lines.jpg)",
        "",
        "## Measured regressions",
        "",
        "| Roof | Competing lines before → after | Named branch matched before → after | All marked folds of that type matched on the roof |",
        "|---|---:|---|---:|",
    ]
    for r in targets[1:]:
        text.append(
            f"| {r['region']} {r['id'].removeprefix('ID_').split('-')[0]} · {r['kind']} | {r['before']} → {r['after']} | {('Yes' if r['beforeMatched'] else 'No')} → {('yes' if r['afterMatched'] else 'no')} | {r['beforeRoofMatches']} → {r['afterRoofMatches']} |"
        )
    text += [
        "",
        "The Christchurch aerial shows three stepped wings. The shorter and longer candidates on the affected wing competed for one measured ridge. The earlier winner drifted outside the 0.5 m tolerance. The new trace follows the full visible seam. The other ridges lie on adjacent wings. The roof now matches two of its three marked ridges.",
        "",
        "On Bern F300A474 the two gable-to-gable candidates straddle the measured crest. A centre line fitted between their gable ends matches it. On Bern 67CF01A4 the retained valley reaches the inward eave corner. The shorter trace stopped on the roof face.",
        "",
        "## Held-out review drawing",
        "",
        "| Roof set | Roofs | False ridges | Missed ridges | All false positives | All missed folds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("previous", "Same benchmark as v17.1"),
        ("firstExtension", "First Bern extension, seen in the first trial"),
        ("confirmation", "Fresh Bern confirmation"),
        ("all", "All distinct roofs"),
    ):
        t = sets[key]
        b = t["totals"]["review"]
        text.append(
            f"| {label} | {t['roofs']:,} | {change(b, 'ridge', 'wrong')} | {change(b, 'ridge', 'missed')} | {change(b, 'all', 'wrong')} | {change(b, 'all', 'missed')} |"
        )
    text += [
        "",
        "### Same 4,562 roofs at three model versions",
        "",
        "| Type | False positives v15 / v17.1 / v18 | Misses v15 / v17.1 / v18 | Reference length covered v17.1 → v18 | Branch identities lost / gained vs v17.1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in KINDS:
        fp = " / ".join(f"{old[k][s]['wrong']:,}" for s in ("v15", "v17.1", "v18"))
        fn = " / ".join(f"{old[k][s]['missed']:,}" for s in ("v15", "v17.1", "v18"))
        text.append(
            f"| {k.title()} | {fp} | {fn} | {change(old, k, 'coveredM', ',.1f')} m | {old[k]['lostVsReview']} / {old[k]['gainedVsReview']} |"
        )
    text += ["", length_followup(rows)]
    counts = old["priorExtraRidges"]
    text += [
        "",
        f"The v17.1 increase of 12 false ridges was a net count. Comparing candidate identities found {len(extras)} newly false ridge traces. The model removed {counts.get('withdrawn', 0)} of these original traces. An ID-level audit records the outcome for each one. [Per-trace audit](previous-extra-ridges.json)",
        "",
        f"The automatic drawing on the original benchmark recorded {change(sets['previous']['totals']['automatic'], 'all', 'wrong')} confirmed false positives and {change(sets['previous']['totals']['automatic'], 'all', 'missed')} missed folds. On the review drawing {change(old, 'all', 'unconfirmed')} predictions had insufficient evidence for a verdict.",
        "",
        "## Mooroolbark human edits",
        "",
    ]
    h = human["totals"]["review"]
    text.append(
        f"Across {len(human['roofs'])} signed roofs, matched folds were {change(h, 'all', 'matched')} of {count(h, 'v18', 'all', 'marked')}. Confirmed false positives were {change(h, 'all', 'wrong')}. Five roofs have partial annotations. The 12 flagged pairs have no signed local verdict. [Signed results](human-edits.json) · [All flagged addresses](flagged-results.json)"
    )
    active = release()[0]
    text += [
        "",
        "## Training and test separation",
        "",
        f"The new weights score whether one axis explains two candidates and how well it follows the fold. Fitting used {active['training']['rows']:,} candidate axes from a roster of {active['training']['roofs']:,} roofs. Operating thresholds were selected on {active['validation']['roofs']:,} separate roofs. Fitting used detector output, measured ridge and valley positions, and deliberately offset or shortened training examples.",
        "",
        "An initial broad merger on the original benchmark reduced confirmed false ridges by 22 but resolved only one of the 14 newly false IDs and missed two more ridges overall. The final policy checks prior duplicate proposals against separate optical peaks and independent endpoints. A full line can move to a photographed seam or a gable centre when the geometry supports it. A pair with distinct evidence stays visible.",
        "",
        f"The final release was frozen before the {sets['confirmation']['roofs']:,}-roof confirmation. The 791-roof first extension had already been inspected in aggregate after the earlier trial. Two further tiles were reserved for confirmation. One contained eligible building records. Each physical building appears in exactly one split. Across all tested roofs {sets['all']['surveyPairs'] - sets['all']['surveyLost']} of {sets['all']['surveyPairs']} separately surveyed close-neighbour pairs kept both original axes and endpoints.",
        "",
        "A match requires the correct fold type, at most 10° angular error, at most 0.5 m line separation and at least half of each line within the comparison band. Each measured branch and prediction can match once. Complete Swiss surveys score unmatched predictions as false. Partial Christchurch references use laser evidence to classify extras, with inconclusive cases reported separately. Christchurch reference axes use imagery to locate height-supported features, so Bern provides the fully survey-derived comparison.",
        "",
        "Bern imagery and 3D building geometry are from © swisstopo. Christchurch imagery was captured for Environment Canterbury by Aerial Surveys and distributed by LINZ under CC BY 4.0. [Swiss aerials](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10) · [Swiss 3D buildings](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta) · [Christchurch aerials](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
        "",
        "[All per-roof scores and edits](held-out-roofs.json.gz) · [Benchmark totals](held-out.json) · [Named reference matches](named-roofs.json)",
    ]
    atomic_text(REPORT / "README.md", "\n".join(text) + "\n")
    print("Report", REPORT, flush=True)


if __name__ == "__main__":
    report()

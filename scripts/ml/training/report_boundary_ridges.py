"""Publish the unchanged photographs, paired scores and replayable boundary-ridge weights."""

import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

from . import evaluate_boundary_ridges as test
from . import learn_boundary_ridges as fit
from .swiss_valley_labels import roof_heights

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

cases, model, OUT = test.cases, test.model, test.OUT
old = cases.old


def profile_earlier_join(r, d):
    claims = {}
    link = d["before"][0]
    axes = [r["sourceLines"][link["incomingSlot"]]["points"], link["points"]]
    for part, points in zip(("source", "peer"), axes, strict=True):
        p = (np.asarray(points) - r["origin"]) * [r["g"], -r["g"]]
        n = model.normal(model.unit(p[1] - p[0]))
        stations = p[0] + np.linspace(0.20, 0.80, 5)[:, None] * (p[1] - p[0])
        xy = stations[:, None] + np.array([-1.5, -0.65, 0, 0.65, 1.5])[None, :, None] * n
        h = roof_heights(xy.reshape(-1, 2), np.asarray(cases.meshes(r["tile"])[r[part]]))[0]
        claims[part] = np.round(h.reshape(5, 5), 3).tolist()
    before = len(d["before"])
    after = len(d["after"])
    survey = cases.reference(r)[0]
    old.corpus.save(
        OUT / "height-step-audit.json",
        dict(
            source=r["source"],
            peer=r["peer"],
            offsetsM=[-1.5, -0.65, 0, 0.65, 1.5],
            heightsM=claims,
            before=before,
            after=after,
            trueCrossings=len(survey),
        ),
    )
    return claims


def chimney():
    parent = cases.data.PARENT
    case = old.read(parent / "chimney-blind-input.json")
    gold = old.read(parent / "chimney-check.json")["farSide"][0]
    g = case["metresPerPixel"]
    with Image.open(parent / "chimney-native.png") as im:
        shell = model.previous.footprint(case["eave"])
        initial, _, _ = model.base.trace(im, shell, g, case["lines"])
        lines, links = model.find(im, shell, g, initial, case["adjoiningRoofs"])
    matches = cases.line_match_pairs(
        [(np.asarray(gold["mark"]) * g).tolist()],
        [(np.asarray(v["points"]) * g).tolist() for v in links],
    )
    audit = dict(
        predictions=len(links),
        surveyed=bool(matches),
        beforeEndpointErrorsM=gold["endpointErrorsM"],
    )
    if matches:
        link = links[matches[0][1]]
        far = np.asarray(link["points"])
        audit.update(
            coveredSegmentM=float(np.linalg.norm(far[1] - far[0]) * g),
            afterEndpointErrorsM=(
                np.linalg.norm(far - np.asarray(gold["mark"]), axis=1) * g
            ).tolist(),
            junctionGapM=float(
                np.linalg.norm(
                    np.asarray(lines[link["incomingSlot"]]["points"])[link["incomingEnd"]] - far[0]
                )
                * g
            ),
        )
    old.corpus.save(OUT / "chimney-check.json", audit)
    return audit


def inspect_misses(job):
    r, marks = job
    image = cases.image(r)
    _, left = fit.possible(r, image)
    _, right = fit.possible(fit.reverse(r), image)
    options, rank = model.reconcile(
        left,
        model.confidence(model.scores(left)),
        right,
        model.confidence(model.scores(right)),
        model.base.paths(r["sourceLines"], r["g"]),
    )
    result = []
    for mark in marks:
        near = np.asarray(mark["sourcePoints"]) * r["g"]
        far = np.asarray(mark["farPoints"]) * r["g"]
        matches = [(i, p) for i, p in enumerate(options) if fit.distance(p.far, far)[0]]
        both = [i for i, p in matches if fit.distance(p.near, near)[0]]
        best = max(both, key=rank.__getitem__) if both else None
        result.append(
            dict(
                source=r["source"],
                peer=r["peer"],
                mark=mark["mark"],
                wasPreviouslyMatched=mark["before"] is not None,
                farCandidate=bool(matches),
                bothSidesCandidate=bool(both),
                bestEligibleScore=float(rank[best]) if both else None,
            )
        )
    return result


def residuals():
    summaries = {}
    for panel in ("recheck", "fresh"):
        cases_for_panel = cases.records(panel)
        prior = old.read(OUT / panel / "per-pair.json")
        jobs = [
            (r, [m for m in q["reference"] if m["after"] is None])
            for r, q in zip(cases_for_panel, prior, strict=True)
            if q["after"]["misses"]
        ]
        with ProcessPoolExecutor(5) as pool:
            rows = [record for group in pool.map(inspect_misses, jobs) for record in group]
        old.corpus.save(OUT / panel / "remaining.json", rows)
        summaries[panel] = dict(
            misses=len(rows),
            noFarCandidate=sum(not r["farCandidate"] for r in rows),
            bothCandidates=sum(r["bothSidesCandidate"] for r in rows),
        )
    return summaries


def check_false_joins(panel):
    scores = old.read(OUT / panel / "per-pair.json")
    draws = list(old.corpus.records(OUT / panel / "drawings.jsonl"))
    result = []
    for r, s, d in zip(cases.records(panel), scores, draws, strict=True):
        for arm in ("before", "after"):
            for j in s["falseJoins"][arm]:
                q = d[arm][j]
                g = r["g"]
                origin = np.asarray(r["origin"]) * g
                near = np.asarray(d["ownedSource"][arm][j]) * g
                near = near[::-1] if q["incomingEnd"] == 1 else near
                profiles = []
                levels = []
                supports = []
                for part, p in (("source", near), ("peer", np.asarray(q["points"]) * g)):
                    mesh = np.asarray(cases.meshes(r["tile"])[r[part]])
                    stations = p[0] + np.linspace(0.2, 0.8, 4)[:, None] * (p[1] - p[0])
                    n = model.normal(model.unit(p[1] - p[0]))
                    xy = (
                        stations[:, None] + np.array([-1.5, -0.65, 0, 0.65, 1.5])[None, :, None] * n
                    )
                    h = roof_heights(((xy - origin) * [1.0, -1.0]).reshape(-1, 2), mesh)[0].reshape(
                        4, 5
                    )
                    profiles.append(
                        [[round(float(z), 3) if np.isfinite(z) else None for z in row] for row in h]
                    )
                    supports.append(bool(fit.measured_faces(p, mesh, origin)))
                    levels.append(cases.seam_height(p, mesh, origin))
                gap = abs(levels[0] - levels[1]) if None not in levels else None
                result.append(
                    dict(
                        source=r["source"],
                        peer=r["peer"],
                        arm=arm,
                        link=j,
                        sourceAndPeerProfilesM=profiles,
                        sourceAndPeerRelief=supports,
                        seamDifferenceM=gap,
                        twoSidedReliefAtSameHeight=all(supports) and gap is not None and gap <= 0.5,
                    )
                )
    old.corpus.save(OUT / panel / "false-join-profiles.json", result)
    return result


def illustrative_cases():
    selected = []
    for panel in ("recheck", "fresh"):
        scores = old.read(OUT / panel / "per-pair.json")
        drawings = list(old.corpus.records(OUT / panel / "drawings.jsonl"))
        if panel == "recheck":
            # One previously published false join, located through its archived prediction.
            index = next(i for i, s in enumerate(scores) if s["before"]["false"] == 1)
        else:
            pool = [
                i
                for i, s in enumerate(scores)
                if s["before"]["misses"] > s["after"]["misses"]
                and s["after"]["bothSidesMatched"]
                and s["after"]["false"] == 0
                and s["after"]["full"]
            ]

            def end_error(d, score):
                errors = []
                for mark in score["reference"]:
                    j = mark["after"]
                    if j is None or mark["before"] is not None:
                        continue
                    for p, t in (
                        (d["ownedSource"]["after"][j], mark["sourcePoints"]),
                        (d["after"][j]["points"], mark["farPoints"]),
                    ):
                        p = np.asarray(p)
                        t = np.asarray(t)
                        errors.append(
                            min(
                                np.linalg.norm(p - t, axis=1).max(),
                                np.linalg.norm(p[::-1] - t, axis=1).max(),
                            )
                            * 0.1
                        )
                return max(errors, default=np.inf)

            precise = [i for i in pool if end_error(drawings[i], scores[i]) <= 0.5]
            pool = precise or pool
            # Show a finite, newly recovered crossing, with both physical ends visible.
            pool.sort(key=lambda i: scores[i]["after"]["markedM"])
            index = (
                pool[len(pool) // 2]
                if pool
                else max(
                    range(len(scores)),
                    key=lambda i: scores[i]["after"]["coveredM"] - scores[i]["before"]["coveredM"],
                )
            )
        drawing = drawings[index]
        r = cases.records(panel)[index]
        selected.append((r, drawing, scores[index]))
        if panel == "recheck":
            profile_earlier_join(r, drawing)
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.45), facecolor="#f8f6ef")
    fig.subplots_adjust(top=0.861, bottom=0.035, left=0.022, right=0.981, wspace=0.023, hspace=0.23)
    fig.text(
        0.025,
        0.957,
        "Where the ridge crosses a shared roof edge",
        color="#18352c",
        weight="bold",
        size=17,
    )
    fig.text(
        0.025,
        0.912,
        "Cross-boundary joins on original 10 cm aerials. Gold marks the shared edge. Green is a match. Coral is a false join.",
        color="#374d47",
        size=9.2,
    )

    def stroke(ax, points, color, width):
        ax.plot(
            *np.asarray(points).T,
            color=color,
            lw=width,
            solid_capstyle="round",
            path_effects=[
                patheffects.Stroke(linewidth=width + 1.25, foreground="#15202b"),
                patheffects.Normal(),
            ],
        )

    for row, (r, d, s) in enumerate(selected):
        photo = cases.image(r)
        g = r["g"]
        outlines = [model.previous.footprint(r[k]) for k in ("sourceEave", "peerEave")]
        frames = [model.base.core.parent.Frame(photo, e, g) for e in outlines]
        edges = model.shared_edges(*frames)
        roofs = outlines[0].union(outlines[1])
        x0, y0, x1, y1 = roofs.bounds
        span = max(x1 - x0, y1 - y0) * 0.55
        cx, cy = (x1 + x0) / 2, (y1 + y0) / 2
        for col, arm in enumerate((None, "before", "after")):
            ax = axes[row, col]
            ax.imshow(photo, interpolation="nearest")
            if arm:
                for a, b, _ in edges:
                    ax.plot(
                        *((np.stack([a, b]) / g).T), color="#ffcc69", lw=1.2, linestyle=(0, (3, 2))
                    )
                for i, q in enumerate(d[arm]):
                    color = "#f08567" if i in s["falseJoins"][arm] else "#65edd2"
                    stroke(ax, d["ownedSource"][arm][i], color, 1.6)
                    stroke(ax, q["points"], color, 2.55)
            ax.set_xlim(cx - span, cx + span)
            ax.set_ylim(cy + span, cy - span)
            ax.axis("off")
            if col == 0:
                title = "Level change" if row == 0 else "Fresh adjoining roofs"
            elif col == 1:
                title = "Previous drawing"
            else:
                title = "Retrained drawing"
            ax.set_title(title, color="#1e3630", size=10, loc="left", weight="bold", pad=4)
    fig.savefig(OUT / "comparison.png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    old.corpus.save(
        OUT / "illustrated-pairs.json",
        [
            dict(source=r["source"], peer=r["peer"], tile=r["tile"], window=r["window"])
            for r, _, _ in selected
        ],
    )


def report():
    prior = old.read(OUT / "recheck/scores.json")
    fresh = old.read(OUT / "fresh/scores.json")
    card = old.read(OUT / "model.json")
    surface = old.read(OUT / "surface-training.json")
    step = old.read(OUT / "height-step-audit.json")
    stack = chimney()
    remaining = residuals()
    profiles = {panel: check_false_joins(panel) for panel in ("recheck", "fresh")}
    additional = next(
        (q for q in profiles["recheck"] if q["arm"] == "after" and q["twoSidedReliefAtSameHeight"]),
        None,
    )
    text = [
        "# Ridges across adjoining roof outlines",
        f"The earlier model missed 17 of 28 surveyed continuations. The new model recovered {len(prior['newlyMatched'])} of those 17. Of the 11 earlier matches, {11 - len(prior['previouslyMatchedNowMissing'])} were retained.",
    ]
    table = [
        "| Evaluation | Model | Misses | False joins | Surveyed length covered | Matched on both roofs | At least 90% of segment |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, record in (("Original recheck", prior), ("Fresh Swiss aerials", fresh)):
        for arm in ("before", "after"):
            m = record["totals"][arm]
            total = m["eligible"]
            length = m["markedM"]
            table.append(
                f"| {name} | {arm.capitalize()} | {m['misses']} / {total} | {m['false']} | {m['coveredM']:.2f} / {length:.2f} m ({100 * m['coveredM'] / length:.1f}%) | {m['bothSidesMatched']} / {total} | {m['full']} / {total} |"
            )
    text.extend(
        [
            "\n".join(table),
            f"The fresh evaluation contains {fresh['pairs']} pairs and {fresh['uniqueRoofs']} distinct buildings from 17 Swiss map tiles. The two predictors used identical, unaltered aerial pixels and the same independently detected input strokes. Their drawings were frozen before the interior surveys were opened for scoring. The score measures the continuation on the neighbouring roof. The separate two-roof check also requires the actual source stroke to match and meet the neighbour within 0.65 m.",
            f"Among the {remaining['fresh']['misses']} fresh misses, {remaining['fresh']['bothCandidates']} had a candidate that matched both surveyed segments. {remaining['fresh']['noFarCandidate']} had no candidate matching the neighbouring segment. The same analysis covers each earlier miss. [Remaining original cases](recheck/remaining.json) · [Remaining fresh cases](fresh/remaining.json)",
            f"Five surveyed profiles across the earlier false join show two level decks at 409.04 m and 408.21 m. The previous model followed the dark step on both buildings. Its new cross-boundary join count on that pair is {step['after']}. [Native photograph](height-step-original.png) · [Height profiles](height-step-audit.json)",
            (
                f"The new flagged join from {additional['source'][3:11]} to {additional['peer'][3:11]} has a ridge-shaped height profile on both roofs. The estimated height difference at the shared edge is {additional['seamDifferenceM']:.3f} m. The receiving roof lacks a surveyed ridge label, so this counts as a false join pending human review. "
                if additional
                else ""
            )
            + "[Original false-join checks](recheck/false-join-profiles.json) · [Fresh false-join checks](fresh/false-join-profiles.json)",
            "![Original photo, previous ridge and retrained ridge](comparison.png)",
            f"The join model trained on {card['trainPairs']} actual adjoining pairs. Another {card['developmentPairs']} geographically separate pairs determined the drawing thresholds. A second classifier learned how a crest looks on {surface['rowsWithSegments']} other training roofs. Its {surface['examples']:,} labelled examples include visible strips, surveyed height steps and pitched crests. Some fitting examples shorten or displace predicted strokes while preserving the photograph. At inference the model looks across both exterior outlines, traces in both directions and checks the ends of the ridge. The fresh evaluation shares neither photos, buildings nor map tiles with fitting.",
            f"The chimney regression traced a {stack['coveredSegmentM']:.2f} m continuation, with a {stack['junctionGapM']:.2f} m gap at the boundary. [Chimney check](chimney-check.json)",
            "The detector is available locally through the ridge predictor with `--boundary-ridges`. The earlier detector remains reproducible with `--crest-continuation`. The current comparison measures adjoining ridges on Swiss imagery. [Original per-pair results](recheck/per-pair.json) · [Fresh per-pair results](fresh/per-pair.json) · [Model weights and calibration](model.json)",
        ]
    )
    (OUT / "README.md").write_text("\n\n".join(text) + "\n")


def archive():
    files = {
        str(p.relative_to(OUT)): p for p in OUT.rglob("*") if p.is_file() and p.name != "run.json"
    }
    ml = Path(model.__file__).parent
    for key in (
        "boundary_ridges",
        "boundary_crest_relief",
        "predict_natural_crest",
        "training/boundary_ridge_cases",
        "training/boundary_ridge_roofs",
        "training/learn_boundary_relief",
        "training/learn_boundary_ridges",
        "training/evaluate_boundary_ridges",
        "training/report_boundary_ridges",
        "tests/test_vicmap_boundary_ridges",
    ):
        files["recipe/" + key + ".py"] = ml / (key + ".py")
    parent = cases.data.PARENT
    manifest = dict(
        schema=1,
        series="physical-ridge-continuation",
        parent=parent.name,
        parentManifest=test.sha(parent / "manifest.json"),
        files={k: test.sha(p) for k, p in files.items()},
    )

    def encode(m):
        return (json.dumps(m, sort_keys=True, separators=(",", ":")) + "\n").encode()

    key = hashlib.sha256(encode(manifest)).hexdigest()[:16]
    dest = parent.parent / key
    manifest["run"] = key
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / "snapshot"
            staged.mkdir()
            for name, src in files.items():
                f = staged / name
                f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, f)
            (staged / "manifest.json").write_bytes(encode(manifest))
            if not dest.exists():
                staged.rename(dest)
    if (dest / "manifest.json").read_bytes() != encode(manifest) or any(
        test.sha(dest / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Archived weights, source or evaluations changed")
    old.corpus.save(
        OUT / "run.json",
        dict(
            id=key,
            parent=parent.name,
            manifest=str(dest / "manifest.json"),
            status="local-evaluation",
        ),
    )
    print("Verified local run", key, flush=True)


if __name__ == "__main__":
    illustrative_cases()
    report()
    archive()

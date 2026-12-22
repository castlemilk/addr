"""Build the per-edge audit, review queue and figure from the published evaluations."""

import csv
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon

from .. import roof_terrace_rims as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import terrace_rim_learning as learning
from . import terrace_rim_trial as trial
from .evaluate_terrace_rims import use_staged
from .notched_surface_corpus import checksum, encoded, load_split
from .small_eave_returns import read, write
from .terrace_rim_results import unzip


def matched(refs, graph, g):
    predictions = [(np.asarray(q["points"]) * g).tolist() for q in graph.get("terraceSteps", [])]
    return {i for i, _ in line_match_pairs(refs.tolist(), predictions)}


def audit(refs, draws):
    lookup = {}
    out = []
    with (trial.OUT.parent / "aerial-terrace-sides" / "step-audit.csv").open() as f:
        for r in csv.DictReader(f):
            lookup[r["roof"], int(r["reference_index"])] = r
    card, w = model.registered()
    for r in refs.values():
        if r["group"] != "original":
            continue
        g = r["metresPerPixel"]
        roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
        refs_ = (
            np.array(
                [q["points"] for q in r["internalLines"] if q["kind"] == "terrace-step"]
            ).reshape(-1, 2, 2)
            * g
        )
        if not len(refs_):
            continue
        matches = np.zeros((0, len(refs_)), bool)
        corrected = matches
        scores = np.array([])
        alt = np.empty((0, 2, 2))
        p = np.empty((0, 2, 2))
        path = trial.WORK / "field-candidates/focus" / (r["id"] + ".npz")
        with np.load(path) as data:
            if data["ok"]:
                p = data["p"]
                x = data["x"]
                alt, scores = model.scored_geometry(
                    p / g, x, int(data["nativeWidth"]), roof, g, w, card["policy"]
                )
                matches = learning.reference_pairs(p, refs_)
                corrected = learning.reference_pairs(alt * g, refs_)
        row, graphs = draws[r["id"]]

        before, after = (
            matched(refs_, graphs[row["drawings"][arm]], g) for arm in ("before", "after")
        )
        for i, ref in enumerate(refs_):
            old = lookup[r["id"], i]
            length = float(np.linalg.norm(ref[0] - ref[1]))
            if abs(length - float(old["length_m"])) > 0.002:
                raise ValueError("Archived step indices changed")
            possible = matches[:, i].any() or corrected[:, i].any()
            best = round(float(scores[corrected[:, i]].max()), 4) if corrected[:, i].any() else None
            out.append(
                dict(
                    id=r["id"],
                    edge=i,
                    metres=round(length, 3),
                    photoSha256=r["image"]["sha256"],
                    referencePixels=(ref / g).round(6).tolist(),
                    bestCorrectedPixels=alt[np.where(corrected[:, i], scores, -1).argmax()]
                    .round(6)
                    .tolist()
                    if corrected[:, i].any()
                    else None,
                    rawCandidatePixels=(p[np.where(matches[:, i], scores, -1).argmax()] / g)
                    .round(6)
                    .tolist()
                    if matches[:, i].any()
                    else None,
                    oldCandidate=bool(int(old["aerial_v3_candidate"])),
                    newCandidate=bool(possible),
                    correctedCandidate=bool(corrected[:, i].any()),
                    bestCorrectedScore=best,
                    before=i in before,
                    after=i in after,
                    newOrOldCandidate=bool(int(old["aerial_v3_candidate"]) or possible),
                )
            )
    with (trial.OUT / "per-step.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return out


def confirmation_errors(refs, draws):
    """Measure the closest parallel survey span for each unmatched extension."""
    rows = []
    for uid, ref in refs.items():
        if ref["group"] != trial.CONFIRM:
            continue
        r, graphs = draws[uid]
        graph = graphs[r["drawings"]["after"]]
        marks = graph.get("terraceSteps", [])
        if not any(q.get("source") == "aerial terrace rim" for q in marks):
            continue
        g = ref["metresPerPixel"]
        p = [np.asarray(q["points"]) * g for q in marks]
        measured = [
            np.asarray(q["points"]) * g for q in ref["internalLines"] if q["kind"] == "terrace-step"
        ]
        assigned = dict(line_match_pairs([s.tolist() for s in measured], [v.tolist() for v in p]))
        for j, (q, path) in enumerate(zip(marks, p, strict=True)):
            if q.get("source") != "aerial terrace rim" or j in assigned.values():
                continue
            vec = path[1] - path[0]
            size = np.linalg.norm(vec)
            u = vec / size
            normal = np.array([-u[1], u[0]])
            near = []
            for i, span in enumerate(measured):
                d = span[1] - span[0]
                length = np.linalg.norm(d)
                angle = np.degrees(np.arccos(np.clip(abs(d @ u / length), 0, 1)))
                along = (span - path[0]) @ u
                overlap = min(size, max(along)) - max(0, min(along))
                if angle > 12 or overlap < 0.45 * min(size, length):
                    continue
                small, large = (span, path) if length <= size else (path, span)
                end_gap = max(LineString(large).distance(Point(pt)) for pt in small)
                near.append(
                    (float(np.mean(abs((span - path[0]) @ normal))), i, float(angle), end_gap)
                )
            row = dict(
                building=uid,
                kind=ref["roofFamily"],
                proposal=q["id"],
                lengthM=round(size, 3),
                photo=ref["image"]["sha256"],
                points=q["points"],
                reference=None,
                axisOffsetM=None,
                shorterEndpointGapM=None,
                angleDeg=None,
                referenceAlreadyMatched=None,
            )
            if near:
                offset, i, angle, gap = min(near)
                row.update(
                    reference=i,
                    axisOffsetM=round(offset, 3),
                    shorterEndpointGapM=round(gap, 3),
                    angleDeg=round(angle, 3),
                    referenceAlreadyMatched=i in assigned,
                )
            rows.append(row)
    with (trial.OUT / "confirmation-errors.csv").open("w") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def figure(cases, refs, draws):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(len(cases), 4, figsize=(11, 2.42 * len(cases) + 0.9))
    cols = ["Aerial", "Released baseline", "Extension rule", "Surveyed steps"]
    for ix, (uid, caption) in enumerate(cases):
        ref = refs[uid]
        row, graphs = draws[uid]
        old = graphs[row["drawings"]["before"]]
        new = graphs[row["drawings"]["after"]]
        with Image.open(ref["image"]["path"]) as f:
            im = np.asarray(f.convert("RGB"))
        e = np.asarray(ref["eave"]["ring"])
        lo = e.min(0) - 7
        hi = e.max(0) + 7
        for j, ax in enumerate(axes[ix]):
            ax.imshow(im)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(hi[1], lo[1])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if ix == 0:
                ax.set_title(cols[j], fontsize=12, loc="left", weight="bold", pad=8)
            if j == 0:
                ax.set_xlabel(caption, loc="left", fontsize=8, color="#293b39", labelpad=3)
            if j == 0:
                continue
            if j == 3:
                marks = [
                    (z, "#ffee9a", "-") for z in ref["internalLines"] if z["kind"] == "terrace-step"
                ]
            else:
                graph = old if j == 1 else new
                marks = [
                    (z, "#00e9c5" if z.get("source") == "aerial terrace rim" else "#a3ddff", "-")
                    for z in graph.get("terraceSteps", [])
                ]
            for a, col, style in marks:
                q = np.asarray(a["points"])
                ax.plot(*q.T, color="#13262c", lw=2.8, solid_capstyle="round")
                ax.plot(*q.T, color=col, lw=1.45, linestyle=style, solid_capstyle="round")
    fig.suptitle(
        "Terrace steps on the original aerials",
        x=0.03,
        y=0.99,
        ha="left",
        fontsize=16,
        weight="bold",
        color="#1e3730",
    )
    fig.legend(
        handles=[
            Line2D([], [], c=c, lw=3, label=s)
            for c, s in [
                ("#7ac8ef", "Previously drawn"),
                ("#00ad92", "Added automatically"),
                ("#c2a239", "Survey reference"),
            ]
        ],
        loc="lower left",
        bbox_to_anchor=(0.025, 0.002),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.03, right=0.99, top=0.925, bottom=0.063, hspace=0.23, wspace=0.075)
    fig.savefig(trial.OUT / "terrace-comparison.png", dpi=150)
    plt.close(fig)


def report():
    use_staged()
    report = read(trial.OUT / "comparison.json")
    root = trial.previous.CORPUS / "runs" / report["run"]
    refs = {
        r["id"]: r
        for part in ("test", "regression", "human-evaluation")
        for r in load_split(read(trial.WORK / "corpus.json"), part)
    }
    seal = {r["id"]: r for r in read(root / "frozen.json")["drawings"]}
    draws = {d["id"]: (seal[d["id"]], d["graphs"]) for d in unzip(root / "drawings.jsonl.gz")}
    scores = unzip(root / "scores.jsonl.gz")
    rows = audit(refs, draws)
    cases = []
    for uid, desc in [
        ("BC613A5C", "BC613A5C · unresolved platform"),
        ("615DFE60", "615DFE60 · recovered step"),
        ("2A7F59B7", "2A7F59B7 · one plane in survey"),
    ]:
        cases.append((next(k for k in refs if k[3:11] == uid), desc))
    wins = [
        r
        for r in scores
        if r["group"] == trial.CONFIRM
        and r["after"]["steps"]["missed"] < r["before"]["steps"]["missed"]
    ]
    if wins:
        pick = max(
            wins, key=lambda r: r["after"]["steps"]["coveredM"] - r["before"]["steps"]["coveredM"]
        )
        cases.append((pick["id"], pick["shortId"] + " · independent confirmation"))
    figure(cases, refs, draws)
    queue = []
    for uid, (r, graphs) in draws.items():
        drawing = graphs[r["drawings"]["after"]]
        first = drawing.get("terraceRimReview", [])
        extensions = [
            q for q in drawing.get("terraceSteps", []) if q.get("source") == "aerial terrace rim"
        ]
        proposals = first if report["automatic"] else [*first, *extensions]
        if proposals:
            queue.append(
                dict(
                    id=uid,
                    group=r["group"],
                    photo=refs[uid]["image"],
                    registeredPhoto=refs[uid].get("registeredPhoto"),
                    coordinates="source pixels",
                    role="model review proposal",
                    status="unreviewed",
                    type="first step" if first else "extension",
                    drawing=r["drawings"]["after"],
                    proposals=proposals,
                )
            )
    (trial.OUT / "review-proposals.jsonl").write_bytes(b"".join(encoded(r) for r in queue))
    errors = confirmation_errors(refs, draws)
    # Keep evaluation-derived machine suggestions out of every fitting split.
    files = {
        "per-step.jsonl": b"".join(encoded(r) for r in rows),
        "confirmation-errors.jsonl": b"".join(encoded(r) for r in errors),
        "review-proposals.jsonl": (trial.OUT / "review-proposals.jsonl").read_bytes(),
    }
    manifest = dict(
        corpus=report["corpus"],
        run=report["run"],
        coordinates="source pixels",
        source="independent survey plus machine diagnostics",
        role="evaluation and unverified review",
        markedSteps=len(rows),
        reviewRoofs=len(queue),
        files={k: checksum(v) for k, v in files.items()},
    )
    manifest["version"] = checksum(encoded(manifest))[:16]
    bank = trial.previous.CORPUS / "annotations"
    bank.mkdir(exist_ok=True)
    target = bank / manifest["version"]
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=bank) as tmp:
            folder = Path(tmp) / "supplement"
            folder.mkdir()
            for name, data in files.items():
                (folder / name).write_bytes(data)
            (folder / "manifest.json").write_bytes(encoded(manifest))
            if not target.exists():
                folder.rename(target)
    if (
        any(checksum((target / k).read_bytes()) != v for k, v in manifest["files"].items())
        or read(target / "manifest.json") != manifest
    ):
        raise ValueError("Versioned diagnostics differ")
    write(trial.OUT / "annotation-index.json", manifest)
    diagnostics = {}
    for k in ("original", *trial.FOCUS):
        sub = [r for r in rows if k == "original" or r["id"][3:11] == k]
        diagnostics[k] = dict(
            marked=len(sub),
            missingBefore=sum(not r["before"] for r in sub),
            missingAfter=sum(not r["after"] for r in sub),
            newCandidate=sum(r["newCandidate"] for r in sub),
            oldCandidate=sum(r["oldCandidate"] for r in sub),
            newOrOldCandidate=sum(r["newOrOldCandidate"] for r in sub),
            lackingCandidate=sum(not r["newOrOldCandidate"] for r in sub),
            heldBack=sum(r["newOrOldCandidate"] and not r["after"] for r in sub),
        )
    result = dict(
        edges=diagnostics,
        reviewRoofs=len(queue),
        reviewSuggestions=sum(len(r["proposals"]) for r in queue),
        cases=cases,
    )
    write(trial.OUT / "step-audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    report()
    os._exit(0)

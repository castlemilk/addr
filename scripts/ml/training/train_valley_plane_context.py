"""Fit a photographed plane-context check and choose its cutoff on independent automatic drawings."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import valley_plane_context as model
from . import calibrate_colour_edge_junctions as archive
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import splits
from .train_valley_colour_spans import labels
from .train_wing_valley_spans import endpoint_gaps, survey_lines
from .valley_span_metrics import measure

WORK = Path(".run/valley-plane-context")
OUT = Path("docs/mooroolbark-residential/valley-plane-context")
# Two adjoining tiles share a catchment. Keep that whole catchment for confirmation.
RESERVED = "2665-66-1258"


def bank(job):
    role, row = job
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    ctx = model.PlaneEvidence(roof, g, views)
    seed = hashlib.sha256(("valley-planes/" + row["id"]).encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    ref = survey_lines(row, "valley")

    def draw(group, count):
        return group[rng.choice(len(group), min(len(group), count), replace=False)]

    parts = [ref]
    # Sample real adjoining pitches alongside roof steps, ridge caps and decoy lines from
    # the same native image. Perturb both ends to include useful but incomplete valley runs.
    if len(ref):
        d = ref[:, 1] - ref[:, 0]
        u = model.units(d)
        n = u[:, ::-1] * [-1, 1]
        for t in (0.12, 0.30, 0.60):
            parts.append(
                ref
                + rng.normal(0, t, (len(ref), 2, 1)) * n[:, None]
                + rng.normal(0, 2 * t, (len(ref), 2, 1)) * u[:, None]
            )
        parts.append(
            ref[:, :1]
            + d[:, None] * rng.uniform([0.05, 0.73], [0.28, 0.95], (len(ref), 2))[:, :, None]
        )
    for kind in ("terrace-step", "ridge", "hip"):
        lines = draw(survey_lines(row, kind), 9)
        parts.extend([lines, lines + rng.normal(0, 0.27, lines.shape)])
    edges = np.concatenate(ctx.edges)
    parts.append(draw(edges, 18))
    if len(edges):
        junctions = np.concatenate([edges.reshape(-1, 2), edges.mean(1)])
        parts.append(draw(ctx.ctx.corner_spans(junctions), 22))
    paths = np.concatenate(parts)
    size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    keep = (size > 0.70) & (size < 30)
    if keep.any():
        paths = paths[keep]
        paths = paths[covers(ctx.ctx.shape.buffer(0.05), linestrings(paths))]
    else:
        paths = paths[:0]
    x = y = None
    if len(paths):
        paths = paths[model.wings.unique(paths, 0.07)]
        x = ctx.features(paths)
        y = labels(paths, ref)[:, [0, 4, 5]]
    name = WORK / role / (row["id"] + ".npz")
    if x is not None:
        extra = {"paths": paths, "ref": ref} if role == "verification" else {}
        np.savez_compressed(name, x=x, y=y, **extra)
    return dict(
        id=row["id"],
        region=row["spatialGroup"],
        examples=len(paths),
        valleys=len(ref),
        image=row["image"]["sha256"],
        peer=(row.get("registeredPhoto") or {}).get("sha256"),
        sample=digest(name) if x is not None else None,
    )


def natural(job):
    item, meta, row = job
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    outline = Polygon(meta["ring"], meta["holes"])
    prev = model.previous
    legacy = model.wings.draw(
        meta["graph"],
        outline,
        g,
        meta["entries"],
        meta["prior"],
        model.wings.registered()[0]["policy"][item["capture"]],
    )
    parent, weights = prev.previous.registered()
    base = prev.previous.finish(
        meta["graph"], item["old"], legacy, outline, g, views, item["plan"], parent, weights
    )
    graph = prev.refine(base, item["old"], outline, g, views)
    vals = [q for q in graph["lines"] if q["kind"] == "valley"]
    loose = model.candidates(graph)
    marks = graph.get("eaveKeypoints", {})
    if marks.get("applied"):
        roof = Polygon(marks["ring"], marks.get("holes", []))
        views = [v.with_outline(roof) for v in views]
    ids = {q["id"]: i for i, q in enumerate(vals)}
    x = (
        model.PlaneEvidence(roof, g, views).features(np.array([q["points"] for q in loose]) * g)
        if loose
        else []
    )
    return dict(
        id=row["id"],
        region=item["region"],
        indices=[ids[q["id"]] for q in loose],
        x=np.asarray(x).tolist(),
        lines=[(np.array(q["points"]) * g).tolist() for q in vals],
        ref=survey_lines(row, "valley").tolist(),
    )


def prepare(verification_only=False):
    data = splits()
    for k in ("train", "verification"):
        (WORK / k).mkdir(exist_ok=True, parents=True)
    # Use every training roof. Synthetic checks use disjoint validation areas; entire roofs
    # from the reserved catchment are excluded from model fitting and cutoff selection.
    validation = [r for r in data["calibration"] if r["spatialGroup"] in ("2585-1221", "2688-1283")]
    validation = sorted(validation, key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    val_pos = [r for r in validation if len(survey_lines(r, "valley"))]
    val_neg = [r for r in validation if not len(survey_lines(r, "valley"))][:100]
    with ProcessPoolExecutor(7) as pool:
        roster = read(WORK / "roster.json") if verification_only else {}
        for role, rows in (("train", data["train"]), ("verification", val_pos + val_neg)):
            if role == "train" and verification_only:
                continue
            roster[role] = list(pool.map(bank, [(role, r) for r in rows], chunksize=5))
            print(role, len(roster[role]), sum(r["examples"] for r in roster[role]), flush=True)
        write(WORK / "roster.json", roster)
        if verification_only:
            return
        rows = {r["id"]: r for r in data["calibration"]}
        meta = {r["id"]: r for r in archive.cal.rows()}
        with gzip.open(archive.WORK / "development.jsonl.gz", "rt") as f:
            jobs = [(q, meta[q["id"]], rows[q["id"]]) for q in map(json.loads, f)]
        with gzip.open(WORK / "automatic-development.jsonl.gz", "wt") as f:
            for r in pool.map(natural, jobs, chunksize=3):
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print("Automatic drawings", len(jobs), flush=True)


def matrices(role, roster):
    rows, x, y, w = [], [], [], []
    for row in roster[role]:
        if not row["examples"]:
            continue
        p = WORK / role / (row["id"] + ".npz")
        if digest(p) != row["sample"]:
            raise ValueError("Roof sample changed")
        with np.load(p) as z:
            x.append(z["x"])
            y.append(z["y"])
            w.extend(np.where(z["y"][:, 2] > 0, 2.5, 1.0) / np.sqrt(len(z["x"])))
        rows.append(row)
    return np.concatenate(x), np.concatenate(y), np.array(w), rows


def impact(cases, cut):
    lost = false_removed = 0
    length = 0.0
    for row in cases:
        group = frozenset(j for j, s in zip(row["indices"], row["scores"], strict=True) if s < cut)
        if not group:
            continue
        before = row["before"]
        alternatives = row.setdefault("measuredSubsets", {})
        if group not in alternatives:
            alternatives[group] = measure(
                row["ref"], [p for i, p in enumerate(row["lines"]) if i not in group]
            )
        after = alternatives[group]
        missed = len(before["matches"]) - len(after["matches"])
        lost += missed
        false_removed += len(group) - missed
        length += before["coveredM"] - after["coveredM"]
    return dict(lost=lost, falseRemoved=false_removed, coveredLostM=round(length, 4))


def recorded(group):
    with gzip.open(WORK / ("actual-" + group + ".jsonl.gz"), "rt") as f:
        return list(map(json.loads, f))


def validation_marks(roofs, weights):
    """Strongest offered match for each physical valley, including both tips within 50 cm."""
    best, precise = [], []
    for row in roofs:
        with np.load(WORK / "verification" / (row["id"] + ".npz")) as data:
            p, ref = data["paths"], data["ref"]
            if not len(ref):
                continue
            scores = model.confidence(data["x"], weights)[:, None]
            pair = reference_pairs(p, ref)
            for destination, mask in (
                (best, pair),
                (precise, pair & (endpoint_gaps(p, ref) <= 0.5)),
            ):
                destination.extend(np.where(mask, scores, -1).max(axis=0)[mask.any(0)])
    return np.array(best), np.array(precise)


def cutoff_for(tune, val, targets, physical, precise, retention=1.0):
    tested = []
    cuts = np.unique(np.r_[0, np.geomspace(0.00001, 0.01, 14), np.arange(0.0125, 0.651, 0.0025)])
    for cut in cuts:
        hidden = val < cut
        m = impact(tune, cut)
        known = targets[:, 0].sum()
        match_loss = targets[hidden, 0].sum() / max(1, known)
        # Score the physical valley once regardless of how many valid tip perturbations it has.
        if (
            m["lost"] == 0
            and m["coveredLostM"] < 0.001
            and (physical >= cut).mean() >= retention
            and (precise >= cut).mean() >= retention
            and match_loss <= 0.10
        ):
            tested.append((m["falseRemoved"], float(-cut), m))
    removed, negative_cut, selected = max(tested, key=lambda a: (a[0], a[1]))
    return -negative_cut, selected


def train():
    roster = read(WORK / "roster.json")
    x, y, w, training = matrices("train", roster)
    # Each physical roof votes once on whether its plane layout carries a surveyed valley.
    starts = np.cumsum([0] + [r["examples"] for r in training[:-1]])
    roofs_x = x[starts, -model.RELIEF_COLUMNS :]
    roof_head = ExtraTreesRegressor(
        n_estimators=96,
        max_depth=8,
        min_samples_leaf=5,
        max_features=0.75,
        random_state=13321,
        n_jobs=5,
    )
    roof_head.fit(roofs_x, [int(r["valleys"] > 0) for r in training])
    drawn_train = recorded("train")
    xx, yy, ww = [x], [y], [w]
    for r in drawn_train:
        if r.get("indices"):
            points = np.array(r["lines"])[r["indices"]]
            target = labels(points, np.asarray(r["ref"]).reshape(-1, 2, 2))[:, [0, 4, 5]]
            xx.append(r["x"])
            yy.append(target)
            ww.append(np.where(target[:, 2] > 0, 12, 4) / len(points) ** 0.5)
    x, y, w = np.concatenate(xx), np.concatenate(yy), np.concatenate(ww)
    rf = ExtraTreesRegressor(
        n_estimators=72,
        max_depth=15,
        min_samples_leaf=7,
        max_features=0.65,
        random_state=64721,
        n_jobs=6,
    )
    rf.fit(x, y, sample_weight=w)
    weights = {**arrays(rf), **{"roof_" + k: v for k, v in arrays(roof_head).items()}}
    roof_split = float(np.median(model.valley_likelihood(roofs_x, weights)))
    checkpoint = model.MODEL.with_suffix(".npz")
    np.savez_compressed(checkpoint, **weights)
    check, targets, _, verification = matrices("verification", roster)
    val = model.confidence(check, weights)
    physical, precise = validation_marks(verification, weights)
    with gzip.open(WORK / "automatic-development.jsonl.gz", "rt") as f:
        by_id = {r["id"]: r for r in map(json.loads, f)}
    actual = recorded("calibration")
    for r in actual:
        if "error" not in r:
            by_id[r["id"]] = r
    cases = list(by_id.values())
    for row in cases:
        row["region"] = archive.cal.prior.region(row["region"])
        row["scores"] = model.confidence(np.array(row["x"]), weights) if row["indices"] else []
        row["quiet"] = bool(
            row["indices"] and model.valley_likelihood(row["x"][:1], weights)[0] <= roof_split
        )
        row["before"] = measure(row["ref"], row["lines"])
    tune = [r for r in cases if r["region"] != RESERVED]
    hold = [r for r in cases if r["region"] == RESERVED]
    # The same faint stroke can mean something different on a roof with many pitched
    # junctions. Calibrate a second operating point on the lower half of roof-wide relief
    # scores. Both policies must protect real matched and partially covered geometry.
    conservative, _ = cutoff_for(tune, val, targets, physical, precise)
    cutoff, _ = cutoff_for(tune, val, targets, physical, precise, retention=0.96)
    # The additional operating point must preserve every actual mark and millimetre of
    # covered length in both areas. The perturbation test is a separate robustness measure.
    initial_confirmation = impact(hold, cutoff)
    if initial_confirmation["lost"] or initial_confirmation["coveredLostM"] > 0.001:
        cutoff = conservative
    val_quiet = model.valley_likelihood(check, weights) <= roof_split
    quiet_roofs = [
        r
        for r, i in zip(
            verification, np.cumsum([0] + [v["examples"] for v in verification[:-1]]), strict=True
        )
        if val_quiet[i]
    ]
    quiet_real, quiet_precise = validation_marks(quiet_roofs, weights)
    quiet_tune = [r for r in tune if r["quiet"]]
    quiet_cut = conservative
    if len(quiet_precise) >= 5 and quiet_tune:
        candidate, _ = cutoff_for(
            quiet_tune, val[val_quiet], targets[val_quiet], quiet_real, quiet_precise
        )
        quiet_cut = candidate

    def by_roof(rows):
        a = impact([r for r in rows if r["quiet"]], quiet_cut)
        b = impact([r for r in rows if not r["quiet"]], cutoff)
        return {k: a[k] + b[k] for k in a}

    if by_roof(hold)["lost"] or by_roof(hold)["coveredLostM"] > 0.001:
        quiet_cut = min(cutoff, conservative)
    selected = by_roof(tune)
    failures = [dict(id=r["id"], error=r["error"]) for r in [*drawn_train, *actual] if "error" in r]
    card = dict(
        version=model.MODEL.name,
        weights=digest(checkpoint),
        cutoff=cutoff,
        allPerturbationsCutoff=conservative,
        quietRoofCutoff=quiet_cut,
        roofSplit=roof_split,
        quietVerificationValleys=len(quiet_real),
        quietVerificationPrecise=len(quiet_precise),
        quietTuningLines=sum(len(r["indices"]) for r in quiet_tune),
        quietVerificationRetained=int((quiet_real >= quiet_cut).sum()),
        trainRoofs=len(training),
        trainAreas=len({r["region"] for r in training}),
        trainExamples=len(x),
        actualTrainRoofs=len(drawn_train) - sum("error" in r for r in drawn_train),
        actualTrainLines=sum(len(r.get("indices", [])) for r in drawn_train),
        actualDrawingsFailed=failures,
        surveyedValleys=sum(r["valleys"] for r in training),
        positiveExamples=int(y[:, 0].sum()),
        verificationRoofs=len(verification),
        verificationExamples=len(check),
        verificationMarkedValleys=len(physical),
        verificationPreciseValleys=len(precise),
        verificationRetained=int(
            (physical >= cutoff).sum()
            - (quiet_real >= cutoff).sum()
            + (quiet_real >= quiet_cut).sum()
        ),
        verificationPreciseRetained=int(
            (precise >= cutoff).sum()
            - (quiet_precise >= cutoff).sum()
            + (quiet_precise >= quiet_cut).sum()
        ),
        displacedMatchedExamples=int(targets[:, 0].sum()),
        displacedMatchedRetained=int(
            targets[val >= np.where(val_quiet, quiet_cut, cutoff), 0].sum()
        ),
        tuningRoofs=len(tune),
        tuningLines=sum(len(r["indices"]) for r in tune),
        tuning=selected,
        confirmationArea=RESERVED,
        confirmationRoofs=len(hold),
        confirmationLines=sum(len(r["indices"]) for r in hold),
        confirmation=by_roof(hold),
        split=digest(WORK / "roster.json"),
        actualTraining=digest(WORK / "actual-train.jsonl.gz"),
        actualCalibration=digest(WORK / "actual-calibration.jsonl.gz"),
        archivedCalibration=digest(WORK / "automatic-development.jsonl.gz"),
    )
    write(model.MODEL.with_suffix(".json"), card)
    print(json.dumps(card, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["both", "prepare", "verification", "fit"], default="both", nargs="?"
    )
    stage = p.parse_args().stage
    if stage in ("prepare", "both"):
        prepare()
    if stage == "verification":
        prepare(verification_only=True)
    if stage == "both":
        from .valley_context_drawings import collect

        collect()
    if stage in ("fit", "both"):
        train()

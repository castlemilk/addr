"""Offline trial using visually screened segments. Never promotes a redraw or a weight."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Polygon

from . import train_redrawn_eaves as previous
from .roof_redraw import BASE, LOCAL, OUT, WORK, digest, read, source, vic, write
from .roof_review_checks import agreement

REPORT = OUT / "visible"
RUN = WORK / "visible"
INSPECTION = REPORT / "inspection.json"
VARIANTS = ("original", "ungated", "guarded", "detailGuarded")


def selection(snapshot, inspection):
    """Allow only a strict subset of the archived experiment on the original split."""
    rows = snapshot["cases"]
    manifest = read(OUT / "detail/ranker.json")
    if not (
        inspection["reviewOnly"]
        and not inspection["trainingEligible"]
        and inspection["detail"] == snapshot["detail"] == digest(OUT / "detail.json")
        and inspection["previousModel"]
        == snapshot["experiment"]
        == digest(OUT / "detail/ranker.json")
        and snapshot["previous"] == digest(OUT / "annotations.json") == manifest["labels"]
    ):
        raise ValueError("Stale inspection")
    candidates = {r["id"]: r for r in rows if r["fitEdges"]}
    roles = previous.partition(rows)
    detail = read(OUT / "detail.json")
    kept = {}
    for check in inspection["cases"]:
        key = check["id"]
        if key in kept or key not in candidates or roles[key] != "fit":
            raise ValueError("Protected, duplicate or unidentified training roof")
        r = candidates[key]
        if (
            not r["reviewOnly"]
            or r["trainingEligible"]
            or r["referenceSeen"]
            or r["humanReviewed"]
            or r["experimentRole"] != "fit"
            or r["annotations"] != detail[str(r["n"])]["annotations"]
            or r["fitEdges"] != manifest["used"][key]
            or check["photo"] != r["sha256"]
            or check["revision"] != r["revision"]
            or check["n"] != r["n"]
            or check["frame"] != r["frame"]
        ):
            raise ValueError("Changed or protected training example")
        available = {v["edge"] for v in r["fitEdges"]}
        yes, no = set(check["keep"]), set(map(int, check["skip"]))
        if (
            yes & no
            or yes | no != available
            or len(yes) != len(check["keep"])
            or not yes
            or any(r["annotations"][0]["edges"][i].get("inferred") for i in yes)
        ):
            raise ValueError("Unreviewed or inferred edge")
        kept[key] = yes
    if set(kept) != set(candidates) or set(kept) != set(manifest["used"]):
        raise ValueError("Incomplete inspection")
    return list(candidates.values()), kept


def halves(im, a, b, n, model, k):
    """Both halves must prefer the same displacement over keeping the eave."""
    if abs(previous.OFF[k]) < 2:
        return 0.0
    mid = (a + b) / 2
    evidence = []
    for start, end in ((a, mid), (mid, b)):
        features = previous.profile(im, start, end, n)
        if features is None:
            return 0.0
        scores = previous.scores(model, features[0])
        if abs(k - int(np.argmax(scores))) > 1:
            return 0.0
        evidence.append(float(scores[k] - scores[8]))
    return max(0.0, min(evidence))


def calibrate(fit, allowed):
    """Estimate how strongly a clean edge can falsely favour a move, by held-out frame."""
    fold_results = []
    with TemporaryDirectory(dir=RUN) as temp:
        for frame in sorted({r["frame"] for r in fit}):
            val = [r for r in fit if r["frame"] == frame]
            locked = set().union(*(previous.tiles(r) for r in val))
            train = [r for r in fit if r["frame"] != frame and not previous.tiles(r) & locked]
            m = previous.train(
                train, {r["id"]: "fit" for r in train}, Path(temp), allowed_edges=allowed
            )
            negatives = []
            positives = []
            for r in val:
                im, _ = source(r)
                for i, a, b, n, length in previous.edges(r["annotations"][0]["ring"]):
                    if i not in allowed[r["id"]] or length * r["g"] < 3:
                        continue
                    for delta in (0, -3, 3):
                        p, q = a + delta * n, b + delta * n
                        k = previous.proposed_offset(im, p, q, n, m)
                        margin = 0.0 if k is None else halves(im, p, q, n, m, k)
                        if delta == 0:
                            negatives.append(margin)
                        else:
                            recovered = k is not None and abs(previous.OFF[k] + delta) <= 1
                            positives.append(margin if recovered else 0.0)
            fold_results.append(
                dict(
                    frame=frame,
                    fit=sorted(m["used"]),
                    checks=[r["id"] for r in val],
                    correctStarts=negatives,
                    shifted=positives,
                )
            )
    cutoff = max(v for f in fold_results for v in f["correctStarts"])
    write(REPORT / "calibration.json", dict(cutoff=cutoff, folds=fold_results))
    return cutoff


def fit_trial(snapshot):
    fit, allowed = selection(snapshot, read(INSPECTION))
    cutoff = calibrate(fit, allowed)
    model = previous.train(fit, {r["id"]: "fit" for r in fit}, REPORT, allowed_edges=allowed)
    if {k: {v["edge"] for v in used} for k, used in model["used"].items()} != allowed:
        raise ValueError("Inspection differs from actual fit")
    model.update(
        type="vicmap-visible-eaves-v1",
        inspection=digest(INSPECTION),
        calibration=digest(REPORT / "calibration.json"),
        cutoff=cutoff,
        trainingEligible=False,
    )
    write(REPORT / "ranker.json", model)
    return model


def approve(im, a, b, n, model, k):
    return halves(im, a, b, n, model, k) > model["cutoff"]


def predict(rows, model):
    """Neither the inspected drawings nor their manual scores are inputs to inference."""
    baselines = read(previous.DRAWINGS)
    if digest(previous.DRAWINGS) != read(OUT / "detail/results.json")["drawingSource"]:
        raise ValueError("Changed baseline")
    # Use exactly the same two-half check on the original detail weights to
    # distinguish the effect of removing examples from the change in policy.
    detail = dict(read(OUT / "detail/ranker.json"), cutoff=model["cutoff"])
    guesses = {}
    for r in rows:
        key = r["id"]
        if key not in baselines:
            continue
        p = baselines[key]["after"]
        result = {version: p["ring"] for version in VARIANTS}
        result["holes"] = p.get("holes", [])
        if not result["holes"]:
            im, _ = source(r)
            for version, gate, weights in (
                ("ungated", None, model),
                ("guarded", approve, model),
                ("detailGuarded", approve, detail),
            ):
                shape = previous.trial(im, p["ring"], r["g"], weights, approve=gate)
                result[version] = list(shape.exterior.coords)[:-1]
        guesses[key] = result
    write(RUN / "predictions.json", guesses)
    return read(RUN / "predictions.json")


def score(rows, guesses, model):
    labels = {
        q["id"]: q
        for q in read(LOCAL / "local-labels.json")
        + read(BASE / "eave-returns/adjacent-labels.json")
    }
    earlier = {r["id"]: r for r in read(OUT / "detail/per-roof.json")}
    if (
        set(guesses) != set(labels)
        or set(earlier) != set(labels)
        or set(guesses) & set(model["used"])
    ):
        raise ValueError("Changed evaluation roster")
    scores = []
    tests = []
    for r in rows:
        key = r["id"]
        if key not in labels:
            continue
        q = labels[key]
        if q["photo"] != r["sha256"] or q["revision"] != r["revision"]:
            raise ValueError("Stale reference")
        truth = Polygon(q["ring"], q.get("holes", []))
        v = guesses[key]
        stats = dict(id=key, n=r["n"], group=r["scope"], detail=earlier[key]["trial"])
        for variant in VARIANTS:
            candidate = Polygon(v[variant], v["holes"])
            if not candidate.is_valid:
                raise ValueError(f"Invalid geometry {key}")
            stats[variant] = agreement(candidate, truth, r["g"])
        if not np.isclose(stats["original"]["iou"], earlier[key]["model"]):
            raise ValueError("Scored a different baseline")
        scores.append(stats)
        if r["scope"] == "edited":
            im, _ = source(r)
            tests.extend(
                dict(id=key, **q) for q in previous.recover(im, q["ring"], r["g"], key, model)
            )
    if len(scores) != len(labels):
        raise ValueError("Incomplete scoring")
    groups = {}
    for scope in ("edited", "accepted", "adjacent"):
        items = [s for s in scores if s["group"] == scope]
        group = dict(count=len(items), detailOverlap=float(np.mean([u["detail"] for u in items])))
        for name in VARIANTS:
            delta = np.array([u[name]["iou"] - u["original"]["iou"] for u in items])
            group[name] = dict(
                iou=float(np.mean([u[name]["iou"] for u in items])),
                improved=int(sum(delta > 1e-7)),
                worsened=int(sum(delta < -1e-7)),
                unchanged=int(sum(abs(delta) <= 1e-7)),
                excessM2=sum(u[name]["excessM2"] for u in items),
                missingM2=sum(u[name]["missingM2"] for u in items),
            )
        groups[scope] = group
    before = {
        (s["id"], s["edge"]): s
        for s in read(OUT / "detail/per-edge.json")
        if s["group"] == "saved edits"
    }
    if set(before) != {(s["id"], s["edge"]) for s in tests}:
        raise ValueError("Different diagnostic edge roster")
    for s in tests:
        old = before[s["id"], s["edge"]]
        if not np.isclose(s["baseline"], old["baseline"]):
            raise ValueError("Different edge perturbation")
        s["detail"] = old["ranker"]
    recovery = {
        name: dict(
            within25cm=sum(s[name] <= 0.25 for s in tests),
            maeM=float(np.mean([s[name] for s in tests])),
        )
        for name in ("detail", "ranker")
    }
    write(REPORT / "per-edge.json", tests)
    write(REPORT / "per-roof.json", scores)
    result = dict(
        reviewOnly=True,
        production=False,
        groups=groups,
        shiftedEdgeCount=len(tests),
        shifted=recovery,
        model=digest(REPORT / "ranker.json"),
        predictions=digest(RUN / "predictions.json"),
        baseline=digest(previous.DRAWINGS),
        snapshot=digest(OUT / "current.json"),
    )
    write(REPORT / "results.json", result)
    return result


def address_audit(snapshot, model):
    """Count sites separately from rings. Never turn an unresolved site into a negative."""
    by_id = {r["id"]: r for r in snapshot["cases"]}
    for a in snapshot["aliases"]:
        by_id[a["id"]] = by_id[a["target"]]
    sites = [
        s for s in vic.records(vic.REPORT / "corpus.jsonl") if s["scope"] == "unlabelled-address"
    ]
    with (OUT / "register.csv").open() as stream:
        registered = {r["id"]: r for r in csv.DictReader(stream)}
    records = []
    for s in sites:
        r = by_id[s["id"]]
        annotations = r["annotations"]
        doubtful = [
            f"{j}.{i}"
            for j, a in enumerate(annotations, 1)
            for i, e in enumerate(a["edges"], 1)
            if e["confidence"] == "low" or e.get("inferred")
        ]
        records.append(
            dict(
                number=r["n"],
                address=s["address"],
                record_id=s["id"],
                outlines=len(annotations),
                confidence=", ".join(a["confidence"] for a in annotations),
                check_edges=" ".join(doubtful),
                risks=registered[r["id"]]["risks"],
                reason=r.get("category", ""),
                notes=r.get("notes", ""),
                experiment_edges=len(model["used"].get(r["id"], [])),
                review=f"../index.html#{r['n']}",
                fieldwork=registered[r["id"]]["fieldwork"],
            )
        )
    if len({s["id"] for s in sites}) != len(records):
        raise ValueError("Duplicate site")
    with (REPORT / "addresses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(
            sorted(records, key=lambda r: (-len(r["check_edges"].split()), r["number"]))
        )


def run():
    RUN.mkdir(exist_ok=True, parents=True)
    snapshot = read(OUT / "current.json")
    model = fit_trial(snapshot)
    rows = previous.include_controls(snapshot["cases"])
    guesses = predict(rows, model)
    print(score(rows, guesses, model))
    address_audit(snapshot, model)


if __name__ == "__main__":
    run()

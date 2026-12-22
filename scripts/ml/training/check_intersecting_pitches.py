"""Freeze drawings on the original 751 stepped roofs and five local human edits, then score."""

import csv
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import intersecting_pitch_valleys as model
from .. import roof_valley_contacts
from ..roof_form_router import envelope_ok
from ..roof_shape_model import estimates
from . import check_valley_contacts as previous
from .small_eave_returns import PICTURED, digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import CORPUS, MODEL, WORK, splits
from .valley_span_metrics import measure

OUT = Path("docs/mooroolbark-residential/intersecting-pitch-valleys")


def stepped(row):
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    exterior = roof.simplify(0.32 / row["metresPerPixel"]).exterior
    p = np.array(exterior.coords[:-1])
    d = model.evidence.units(np.roll(p, -1, axis=0) - p)
    turns = model.evidence.cross(np.roll(d, 1, axis=0), d) * (1 if exterior.is_ccw else -1)
    return bool((turns < -0.55).any())


def predict(task):
    row, graph = task
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    parent = roof_valley_contacts.revise(graph, views, roof, g)
    family = parent.get("roofForm", {}).get("family")
    result = parent
    pool = []
    if model.allowed(parent, roof, g):
        card, weights = model.registered()
        p, x, old = model.features(parent, views, roof, g)
        s = estimates(x, weights).ravel() if len(x) else np.empty(0)
        n = len(p) - len(old)
        links = model.anchored(p[:n], roof, g, parent["lines"])
        returns = model.step_returns(parent, roof, g, views)
        result = model.apply(
            parent,
            roof,
            g,
            family,
            p,
            s,
            old,
            card,
            returns,
            links,
            views=views,
            source_photo=row["image"]["sha256"],
        )
        if row["split"] == "human-evaluation":
            pool = [
                dict(points=q.tolist(), score=round(float(b), 5), anchored=bool(a))
                for q, b, a in zip(p[:n], s[:n], links, strict=True)
            ]
        if result is not parent and not envelope_ok(result, roof, g):
            raise ValueError("Invalid drawing on " + row["id"])
    return dict(
        id=row["id"],
        family=family,
        before=[q["points"] for q in parent["lines"] if q["kind"] == "valley"],
        after=[q["points"] for q in result["lines"] if q["kind"] == "valley"],
        decisions=result.get("intersectingPitchModel"),
        candidates=pool,
    )


def population():
    parts = splits()
    return parts["test"] + [r for r in parts["human-evaluation"] if r["id"] != PICTURED]


def implementations():
    from .. import registered_valley_junctions

    return {
        p.name: digest(p)
        for p in (
            Path(model.__file__),
            Path(model.evidence.__file__),
            Path(registered_valley_junctions.__file__),
            registered_valley_junctions.INDEX,
            MODEL.with_suffix(".npz"),
        )
    }


def freeze():
    roster = population()
    release = digest(MODEL.with_suffix(".json"))
    parents = {q["id"]: q for q in read(previous.RUN / "frozen.json")["drawings"]}
    with gzip.open(previous.RUN / "drawings.jsonl.gz", "rt") as f:
        graphs = {r["id"]: r["graphs"] for r in map(json.loads, f)}
    tasks = []
    for r in roster:
        stamp = parents[r["id"]]
        key = stamp["drawings"]["after"]
        graph = graphs[r["id"]][key]
        raw = (json.dumps(graph, separators=(",", ":")) + "\n").encode()
        if (
            hashlib.sha256(raw).hexdigest() != key
            or stamp["photo"] != r["image"]["sha256"]
            or stamp["pairedPhoto"] != (r.get("registeredPhoto") or {}).get("sha256")
        ):
            raise ValueError("The frozen parent drawing or original photograph changed")
        tasks.append(
            (
                {
                    k: r[k]
                    for k in ("id", "image", "registeredPhoto", "eave", "metresPerPixel", "split")
                },
                graph,
            )
        )
    with ProcessPoolExecutor(6) as workers:
        predictions = list(workers.map(predict, tasks, chunksize=4))
    frozen = WORK / "sealed-drawings.jsonl"
    frozen.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in predictions))
    write(
        WORK / "drawing-seal.json",
        dict(
            drawings=digest(frozen),
            card=release,
            implementations=implementations(),
            roofs=len(predictions),
        ),
    )


def report():
    seal = read(WORK / "drawing-seal.json")
    frozen = WORK / "sealed-drawings.jsonl"
    if (
        digest(frozen) != seal["drawings"]
        or digest(MODEL.with_suffix(".json")) != seal["card"]
        or implementations() != seal["implementations"]
    ):
        raise ValueError("Predictions or weights changed before judging")
    preds = {q["id"]: q for q in map(json.loads, frozen.open())}
    groups = {}
    detail, local = [], []
    for r in population():
        p = preds[r["id"]]
        g = r["metresPerPixel"]
        human = r["split"] == "human-evaluation"
        refs = [
            (np.asarray(q["points"]) * g).tolist()
            for q in r["internalLines"]
            if q["kind"] == "valley"
        ]
        group = (
            "Mooroolbark other human edits"
            if human
            else "stepped survey test"
            if stepped(r)
            else "unstepped survey control"
        )
        stats = groups.setdefault(
            group,
            dict(
                roofs=0, changed=0, newMatches=0, lostMatches=0, before=Counter(), after=Counter()
            ),
        )
        stats["roofs"] += 1
        stats["changed"] += p["before"] != p["after"]
        matches = {}
        flat = dict(roof=r["id"], scene=r.get("scene", ""), group=group)
        for arm in ("before", "after"):
            vals = previous.metrics(refs, p[arm], g, not human or r["foldsComplete"])
            m = measure(refs, [(np.array(q) * g).tolist() for q in p[arm]])
            matches[arm] = set(m["matches"])
            vals["whole"] = len(m["whole"])
            stats[arm].update(vals)
            flat.update({arm + "_" + k: v for k, v in vals.items()})
        stats["newMatches"] += len(matches["after"] - matches["before"])
        stats["lostMatches"] += len(matches["before"] - matches["after"])
        if human:
            candidates = p["candidates"]
            paths = np.array([c["points"] for c in candidates]).reshape(-1, 2, 2) * g
            pairs = reference_pairs(paths, refs)
            marks = []
            for i, q in enumerate(refs):
                ix = np.flatnonzero(pairs[:, i])
                marks.append(
                    dict(
                        ref=i + 1,
                        lengthM=round(float(np.linalg.norm(np.subtract(*q))), 3),
                        before=i in matches["before"],
                        after=i in matches["after"],
                        coveredM={
                            arm: round(
                                measure([q], (np.asarray(p[arm]) * g).tolist())["coveredM"], 3
                            )
                            for arm in ("before", "after")
                        },
                        candidates=len(ix),
                        bestCandidate=max((candidates[j]["score"] for j in ix), default=None),
                    )
                )
            local.append(
                {
                    **flat,
                    "complete": r["foldsComplete"],
                    "parentFamily": p["family"],
                    "marks": marks,
                }
            )
        detail.append(flat)
    earlier = read(previous.OUT / "comparison.json")["groups"]
    for key, stats in groups.items():
        for arm in ("before", "after"):
            stats[arm] = {k: round(v, 3) for k, v in stats[arm].items()}
        expected = (
            earlier[key]["after"]
            if key in earlier
            else {
                k: v - earlier["stepped survey test"]["after"][k]
                for k, v in earlier["survey test"]["after"].items()
            }
        )
        if any(abs(stats["before"][k] - v) > 0.002 for k, v in expected.items()):
            raise ValueError("Different comparison baseline in " + key)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        csvout = csv.DictWriter(f, list(detail[0]))
        csvout.writeheader()
        csvout.writerows(detail)
    write(
        OUT / "comparison.json",
        dict(
            version=model.VERSION,
            frozen=seal,
            weights=digest(MODEL.with_suffix(".npz")),
            parent=previous.RUN.name,
            corpus=CORPUS.name,
            humanSet=digest(CORPUS / "human-evaluation.jsonl"),
            surveySet=digest(CORPUS / "test.jsonl"),
            groups=groups,
            local=local,
        ),
    )
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    freeze()
    report()

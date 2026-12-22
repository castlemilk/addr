"""Preserve actual T-stops and test whether both endpoints of a new fold have roof support."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.geometry.polygon import orient

from . import draw_vicmap_rescue_moves as moves
from . import vicmap_rescue_roofs as roofs
from .vicmap_rescue_roofs import OUT

FINAL = OUT / "endpoint-check"
model = moves.model


@lru_cache(maxsize=1)
def new_roofs():
    groups = roofs.roster()
    existing = [z for rows in groups.values() for z in rows] + moves.bank.extras()
    ids = {r["id"] for _, r in existing}
    photos = {roofs.source.vectors.chip(k, r) for k, r in existing}
    cells = {r["spatialGroup"] for _, r in groups["fresh"]}
    possible = [
        r
        for r in roofs.corpus.records(roofs.corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in ids
        and r["image"]["sha256"] not in photos
        and roofs.sources.viable(r)
    ]
    out = []
    for cell in sorted(cells):
        subset = roofs.source.order(
            [r for r in possible if r["spatialGroup"] == cell], "native-fold-terminal-confirmation/"
        )
        for r in subset[:3]:
            if r["id"] in ids or r["image"]["sha256"] in photos:
                raise ValueError("Reused photo or roof")
            ids.add(r["id"])
            photos.add(r["image"]["sha256"])
            out.append(("ch-endpoint-fresh", roofs.sources.survey_row(r)))
    return out


def enroll():
    rows = new_roofs()
    record = [
        dict(id=r["id"], cell=r["spatialGroup"], chip=roofs.source.vectors.chip(k, r))
        for k, r in rows
    ]
    dest = FINAL / "enrollment.json"
    if dest.exists() and json.loads(dest.read_bytes()) != record:
        raise ValueError("Endpoint confirmation changed")
    roofs.corpus.save(dest, record)
    roofs.source.vectors.make_maps(rows)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(moves.first.fit.prepared, rows, chunksize=2))
    print("Independent final confirmation roofs", len(rows), flush=True)


def terminal_slip(old, new, peers):
    """An existing fold terminating on the interior of a crossing fold must keep an endpoint there."""
    length, direction = model.axes(old[None])
    if not len(peers) or length[0] < 1.0e-6:
        return 0.0
    sizes, dirs = model.axes(peers)
    station = np.einsum("end,nd->en", old[:, None] - peers[:, 0], dirs)
    distance = model.segment_dist(old, peers)
    anchored = (
        (distance <= 0.18)
        & (station > 0.4)
        & (station < sizes[None] - 0.4)
        & (abs(dirs @ direction[0])[None] < 0.92)
    )
    if not anchored.any():
        return 0.0
    nearest = np.linalg.norm(old[:, None] - new[None, :], axis=2).min(1)
    return float(nearest[anchored.any(1)].max())


def endpoint_evidence(p, peers, polygon, g):
    v = p[1] - p[0]
    length = np.linalg.norm(v)
    u = v / max(length, 1.0e-8)
    support = np.array([polygon.boundary.distance(Point(t)) for t in p])
    if len(peers):
        _, dirs = model.axes(peers)
        transverse = peers[abs(dirs @ u) < 0.94]
        if len(transverse):
            support = np.minimum(support, model.segment_dist(p, transverse).min(1))
    poly = orient(polygon.simplify(max(0.22, 2 * g), preserve_topology=True), sign=1)
    vertices = np.asarray(poly.exterior.coords)[:-1]
    left = vertices - np.roll(vertices, 1, axis=0)
    right = np.roll(vertices, -1, axis=0) - vertices
    left /= np.linalg.norm(left, axis=1)[:, None].clip(1.0e-8)
    right /= np.linalg.norm(right, axis=1)[:, None].clip(1.0e-8)
    corner = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0] > 0.48
    ambiguous = False
    for i, t in enumerate(p):
        ix = np.argmin(np.linalg.norm(t - vertices, axis=1))
        direction = u if i == 0 else -u
        bisector = -left[ix] + right[ix]
        bisector /= max(1.0e-8, np.linalg.norm(bisector))
        if (
            corner[ix]
            and np.linalg.norm(t - vertices[ix]) < max(0.35, 2.5 * g)
            and direction @ bisector > 0.88
        ):
            ambiguous = True
    return [float(v) for v in support], bool(ambiguous)


def evidence(r, doc, edits):
    from shapely.affinity import scale
    from shapely.geometry import Polygon

    if "eave" in r:
        poly = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    else:
        poly = Polygon(r["rings"][0], r["rings"][1:])
    g = doc["g"]
    poly = scale(poly, xfact=g, yfact=g, origin=(0, 0))
    b = doc["base"]
    out = []
    for e in edits:
        if e["action"] == "remove":
            out.append(dict(slip=0.0, endDistance=[], corner=False))
            continue
        p = model.path(e["after"]) * g
        others = (
            np.asarray([model.path(q) for i, q in enumerate(b) if i not in e["replaces"]]).reshape(
                -1, 2, 2
            )
            * g
        )
        slip = max((terminal_slip(model.path(q) * g, p, others) for q in e["before"]), default=0.0)
        ds, corner = endpoint_evidence(p, others, poly, g)
        out.append(dict(slip=slip, endDistance=ds, corner=corner))
    return out


OPTIONS = {"legacy": dict(protect=False, pixels=1000.0, corner=False)}
for pixels in (1.5, 2.5, 3.5, 5.0, 8.0, 1000.0):
    for corner in (False, True):
        OPTIONS[f"{pixels:g}px" + ("-class" if corner else "")] = dict(
            protect=True, pixels=pixels, corner=corner
        )


def protect(doc, edits, evidence_rows, rule):
    live = {i: v for i, v in enumerate(doc["base"])}
    accepted = []
    rejected = []
    for e, info in zip(edits, evidence_rows, strict=True):
        rejected_reason = None
        if rule["protect"] and info["slip"] > max(0.32, 2.5 * doc["g"]):
            rejected_reason = "older T-junction would become a through line"
        if e["action"] == "add":
            if rule["pixels"] < 1000 and max(info["endDistance"]) > np.clip(
                rule["pixels"] * doc["g"], 0.12, 1.25
            ):
                rejected_reason = "unattached endpoint"
            if rule["corner"] and e["after"]["kind"] == "ridge" and info["corner"]:
                rejected_reason = "new ridge follows a convex hip corner"
        if rejected_reason:
            rejected.append(
                dict(action=e["action"], kind=e["after"]["kind"], reason=rejected_reason, **info)
            )
            continue
        ids = e["replaces"]
        if any(i not in live or live[i] != p for i, p in zip(ids, e["before"], strict=True)):
            continue
        if e["after"] is not None:
            p = model.path(e["after"])
            if any(
                model.graph.conflicts(p, model.path(z), doc["g"])
                or model.same_axis(p, model.path(z), doc["g"])
                for i, z in live.items()
                if i not in ids
            ):
                rejected.append(
                    dict(
                        action=e["action"],
                        kind=e["after"]["kind"],
                        reason="conflict with retained fold",
                        **info,
                    )
                )
                continue
        for i in ids:
            del live[i]
        if e["after"] is not None:
            live[e["slot"]] = e["after"]
        accepted.append(e)
    return [live[i] for i in sorted(live)], accepted, rejected


def packet(k, r, fresh=False):
    doc = moves.packet(k, r, fresh)
    cfg = moves.card()
    _, ed = moves.draw(doc, cfg["options"][cfg["selected"]])
    return doc, ed, evidence(r, doc, ed)


def development(job):
    cv2.setNumThreads(1)
    k, r = job
    if k not in (
        "tune",
        "ch-train",
        "ch-extra",
        "ch-compound-dev",
        "ch-gate-dev",
        "ch-attachment-dev",
    ):
        raise ValueError("Wrong split in endpoint calibration")
    doc, ed, info = packet(k, r)
    marks = moves.first.fit.field.labels(k, r)
    complete = k.startswith("ch-")
    cache = {}
    out = {}
    for name, rule in OPTIONS.items():
        ls, _, _ = protect(doc, ed, info, rule)
        sig = json.dumps(ls, sort_keys=True)
        if sig not in cache:
            cache[sig] = moves.first.score(marks, complete, ls, doc["g"])[1]
        out[name] = cache[sig]
    out["base"] = moves.first.score(marks, complete, doc["base"], doc["g"])[1]
    return ("survey" if complete else "native"), out


def calibrate():
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(development, roofs.roster()["dev"], chunksize=2))
    totals = {
        d: {n: moves.first.accumulated(v[n] for k, v in rows if k == d) for n in ["base", *OPTIONS]}
        for d in ("native", "survey")
    }

    def rank(n):
        s, local = totals["survey"][n], totals["native"][n]
        s0, l0 = totals["survey"]["base"], totals["native"]["base"]
        safe = (
            s["missed"] <= s0["missed"]
            and s["confirmedFalse"] <= s0["confirmedFalse"]
            and s["coveredM"] >= s0["coveredM"]
            and local["missed"] <= l0["missed"]
            and local["coveredM"] >= l0["coveredM"] - 0.03
        )

        def gain(a, b):
            return (
                2 * (b["missed"] - a["missed"])
                + 0.15 * (a["coveredM"] - b["coveredM"])
                + 0.35 * (a["full"] - b["full"])
                + 0.45 * (b["confirmedFalse"] - a["confirmedFalse"])
            ) / max(1, b["marked"])

        return safe, 0.8 * gain(s, s0) + 0.2 * gain(local, l0)

    # Maintaining an established T-stop is a structural invariant. 'legacy' is an ablation.
    best = max((n for n in OPTIONS if n != "legacy"), key=rank)
    roofs.corpus.save(
        FINAL / "policy.json",
        dict(
            selected=best,
            options=OPTIONS,
            totals=totals,
            ranks={n: list(rank(n)) for n in OPTIONS},
            code=moves.first.old.sha(Path(__file__)),
            previous=moves.first.old.sha(OUT / "move-seal.json"),
        ),
    )
    print(
        "Selected endpoint rule",
        best,
        {
            k: [v[best][n] - v["base"][n] for n in ("missed", "confirmedFalse", "coveredM")]
            for k, v in totals.items()
        },
        flush=True,
    )


def card():
    doc = json.loads((FINAL / "policy.json").read_bytes())
    if doc["code"] != moves.first.old.sha(Path(__file__)) or doc["previous"] != moves.first.old.sha(
        OUT / "move-seal.json"
    ):
        raise ValueError("Changed endpoint model")
    return doc


def blind(job):
    cv2.setNumThreads(1)
    k, r = job
    r = roofs.sources.survey_row(r)
    doc, ed, info = packet(k, r)
    cfg = card()
    ls, kept, blocked = protect(doc, ed, info, cfg["options"][cfg["selected"]])
    raw = roofs.source.input_for(k, r)
    return dict(
        id=r["id"],
        role=k,
        chip=doc["chip"],
        g=doc["g"],
        swiss=raw["swiss"],
        vicmap=raw["vicmap"],
        previous=doc["base"],
        revised=ls,
        edits=kept,
        blocked=blocked,
        ranked=[v["after"] for v in doc["choices"]] if k == "human" else [],
    )


def bindings():
    return {
        p: moves.first.old.sha(FINAL / p)
        for p in ("policy.json", "enrollment.json", "drawings.jsonl")
    }


def freeze():
    groups = roofs.roster()
    jobs = groups["historic"] + groups["fresh"] + new_roofs()
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(blind, jobs, chunksize=2))
    roofs.corpus.jsonl(FINAL / "drawings.jsonl", rows)
    roofs.corpus.save(FINAL / "seal.json", bindings())
    print("Sealed guarded roofs", len(rows), flush=True)


def predict(uid):
    r = next(
        q for q in roofs.corpus.records(moves.first.old.parent("corpus.jsonl")) if q["id"] == uid
    )
    doc, ed, info = packet("predict", r, True)
    cfg = card()
    lines, kept, blocked = protect(doc, ed, info, cfg["options"][cfg["selected"]])
    return dict(id=uid, chip=doc["chip"], g=doc["g"], lines=lines, edits=kept, blocked=blocked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["enroll", "calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    arg = p.parse_args()
    if arg.mode == "predict":
        print(json.dumps(predict(arg.id), allow_nan=False))
    else:
        {"enroll": enroll, "calibrate": calibrate, "freeze": freeze}[arg.mode]()

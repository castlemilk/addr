"""Choose one existing side of a duplicate pair from native optical evidence and eave geometry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from sklearn.linear_model import LogisticRegression

from . import preserve_vicmap_crest as crest
from . import vicmap_rescue_roofs as roofs
from .vicmap_rescue_roofs import OUT

fit, model, ends = crest.fit, crest.model, crest.ends
FINAL = OUT / "pair-check"


@lru_cache(maxsize=1)
def new_roofs():
    groups = roofs.roster()
    existing = (
        [a for group in groups.values() for a in group]
        + ends.new_roofs()
        + crest.new_roofs()
        + ends.moves.bank.extras()
    )
    ids = {r["id"] for _, r in existing}
    chips = {roofs.source.vectors.chip(k, r) for k, r in existing}
    cells = {r["spatialGroup"] for _, r in groups["fresh"]}
    pool = [
        r
        for r in roofs.corpus.records(roofs.corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in ids
        and r["image"]["sha256"] not in chips
        and roofs.sources.viable(r)
    ]
    result = []
    for cell in sorted(cells):
        batch = roofs.source.order(
            [r for r in pool if r["spatialGroup"] == cell], "independent-parallel-side/"
        )[:3]
        for r in batch:
            if r["id"] in ids or r["image"]["sha256"] in chips:
                raise ValueError("Roof or image occurs in more than one test")
            ids.add(r["id"])
            chips.add(r["image"]["sha256"])
            result.append(("ch-pair-fresh", roofs.sources.survey_row(r)))
    return result


def enroll():
    rows = new_roofs()
    path = FINAL / "enrollment.json"
    doc = [
        dict(id=r["id"], cell=r["spatialGroup"], chip=roofs.source.vectors.chip(k, r))
        for k, r in rows
    ]
    if path.exists() and crest.read(path) != doc:
        raise ValueError("New confirmation changed")
    roofs.corpus.save(path, doc)
    roofs.source.vectors.make_maps(rows)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit.prepared, rows, chunksize=2))
    print("Reserved side-selection confirmation", len(rows), flush=True)


def near(p, q):
    length, axes = model.axes(p)
    size, axis = model.axes(q[None])
    s = (p - q[0]) @ axis[0]
    overlap = np.minimum(s.max(1), size[0]) - np.maximum(s.min(1), 0)
    offset = abs((p.mean(1) - q.mean(0)) @ (axis[0, ::-1] * [-1, 1]))
    return np.flatnonzero(
        (abs(axes @ axis[0]) >= np.cos(np.deg2rad(8)))
        & (overlap >= 0.72 * np.maximum(length, size[0]))
        & (offset <= np.clip(0.08 * np.minimum(length, size[0]), 0.50, 1.25))
    )


def across(polygon, paths, g):
    radius = (
        np.hypot(polygon.bounds[2] - polygon.bounds[0], polygon.bounds[3] - polygon.bounds[1]) + 2
    )
    _, axes = model.axes(paths)
    values = []
    for p, u in zip(paths, axes, strict=True):
        normal = u[::-1] * [-1, 1]
        balance = []
        width = []
        for t in (0.14, 0.32, 0.5, 0.68, 0.86):
            pos = p[0] + (p[1] - p[0]) * t
            cut = polygon.intersection(LineString([pos - radius * normal, pos + radius * normal]))
            pieces = [cut] if cut.geom_type == "LineString" else list(getattr(cut, "geoms", ()))
            pieces = [
                z
                for z in pieces
                if z.geom_type == "LineString"
                and not z.is_empty
                and z.distance(Point(pos)) < 0.03 / g
            ]
            if not pieces:
                continue
            stations = (np.array(max(pieces, key=lambda z: z.length).coords) - pos) @ normal * g
            span = max(0.02, stations.max() - stations.min())
            balance.append(abs(stations.max() + stations.min()) / span)
            width.append(span)
        eave = sorted(polygon.boundary.distance(Point(pos)) * g for pos in p)
        values.append(
            [
                len(balance) / 5,
                np.mean(balance) if balance else 1.0,
                max(balance, default=1.0),
                np.mean(width) if width else 0.0,
                np.ptp(width) if width else 0.0,
                *eave,
            ]
        )
    return np.asarray(values)


def features(r, a, indices, kinds):
    g = float(a["g"])
    q = r["eave"] if "eave" in r else dict(ring=r["rings"][0], holes=r["rings"][1:])
    polygon = Polygon(q["ring"], q["holes"])
    x = a["x"][indices]
    optical = model.graph.probabilities(fit.weights(), x)
    posterior = optical[np.arange(len(x)), kinds + 1]
    signal = x[np.arange(len(x))[:, None], 4 + kinds[:, None] * 9 + np.arange(9)]
    fp = across(polygon, a["paths"][indices], g)
    return np.column_stack([x, signal, fp, posterior, np.log(np.clip(posterior, 1e-6, 1))])


def sample_pairs(base, p, g, natural):
    lengths, _ = model.axes(p * g)
    pairs = set()
    for i, b in enumerate(base):
        k = model.KINDS.index(b["kind"])
        ids = near(p * g, p[i] * g)
        others = [int(j) for j in ids if i < j < len(base) and base[j]["kind"] == b["kind"]]
        if natural:
            raw = [
                j
                for j in ids
                if j >= len(base)
                and min(
                    np.linalg.norm(p[j] - p[i], axis=1).max(),
                    np.linalg.norm(p[j, ::-1] - p[i], axis=1).max(),
                )
                * g
                >= 0.13
            ]
            if raw:
                ordered = sorted(
                    raw,
                    key=lambda j: (
                        np.linalg.norm(p[j].mean(0) - p[i].mean(0)),
                        abs(lengths[j] - lengths[i]),
                        j,
                    ),
                )
                others.extend(
                    ordered[j]
                    for j in np.unique(
                        np.linspace(0, len(ordered) - 1, min(7, len(ordered)), dtype=int)
                    )
                )
        pairs.update((i, int(j), k) for j in others)
    return sorted(pairs)


def candidates(job):
    cv2.setNumThreads(1)
    k, r, learning = job
    if learning and k not in ("ch-fit", "fit", "added-fit", "earlier"):
        raise ValueError("Pair learner requires distinct training roofs")
    if not learning and k not in (
        "ch-train",
        "ch-extra",
        "ch-compound-dev",
        "ch-gate-dev",
        "ch-attachment-dev",
        "tune",
    ):
        raise ValueError("Pair selection requires development roofs")
    a = fit.pack(k, r)
    base = json.loads(str(a["base"]))
    g = float(a["g"])
    p = a["paths"]
    pairs = sample_pairs(base, p, g, learning)
    if not pairs:
        return None
    keys = sorted({(t, kind) for i, j, kind in pairs for t in (i, j)})
    idx = np.array([t for t, _ in keys])
    kinds = np.array([ki for _, ki in keys])
    ix = {q: j for j, q in enumerate(keys)}
    x = features(r, a, idx, kinds)
    physical = p[idx] * g
    marks = fit.field.labels(k, r)
    worth = np.zeros(len(x))
    for m in marks:
        if m["kind"] not in model.KINDS or len(m["points"]) != 2:
            continue
        mark = model.path(m) * g
        hit, quality = fit.agreement(physical, mark)
        error = np.minimum(
            np.linalg.norm(physical - mark, axis=2).max(1),
            np.linalg.norm(physical[:, ::-1] - mark, axis=2).max(1),
        )
        # The registered type match takes precedence, then the full span and aligned endpoints.
        value = hit * (2 + 0.8 * (quality >= 0.9)) + quality + 0.32 * np.exp(-np.minimum(error, 12))
        worth = np.maximum(worth, np.where(kinds == model.KINDS.index(m["kind"]), value, 0))
    if not learning:
        incumbent = crest.evidence(a)[0]
    xx = []
    yy = []
    wt = []
    prior = []
    raw = []
    for i, j, kind in pairs:
        u, v = ix[i, kind], ix[j, kind]
        dif = worth[u] - worth[v]
        if max(worth[u], worth[v]) < 2 or abs(dif) < 0.025:
            continue
        xx.append(x[u] - x[v])
        yy.append(int(dif > 0))
        wt.append(min(3.5, abs(dif)) * (2.5 if j < len(base) else 1.0))
        if not learning:
            prior.append(float(incumbent[i] - incumbent[j]))
            raw.append(float(x[u, -1] - x[v, -1]))
    if not xx:
        return None
    return r["id"], np.array(xx), np.array(yy), np.array(wt), np.array(prior), np.array(raw)


def train():
    jobs = roofs.roster()["fit"] + ends.moves.bank.extras()
    with ProcessPoolExecutor(6) as pool:
        items = [
            v
            for v in pool.map(candidates, [(k, r, True) for k, r in jobs], chunksize=2)
            if v is not None
        ]
    x = np.vstack([v[1] for v in items])
    y = np.concatenate([v[2] for v in items])
    w = np.concatenate([v[3] / max(1, len(v[3]) / 28) for v in items])
    # Differences and their reversals have identical physical meaning. A zero intercept
    # makes the preference reverse exactly when the pair is supplied in the other order.
    scale = np.sqrt(np.average(x**2, axis=0, weights=w)).clip(0.04)
    z = np.clip(x / scale, -6, 6)
    outputs = {"scale": scale}
    for strength in (0.008, 0.04, 0.2):
        learner = LogisticRegression(C=strength, fit_intercept=False, solver="lbfgs", max_iter=400)
        learner.fit(np.vstack([z, -z]), np.r_[y, 1 - y], sample_weight=np.tile(w, 2))
        outputs[str(strength)] = learner.coef_[0]
    dest = FINAL / "weights.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **outputs)
    roofs.corpus.save(
        FINAL / "training.json",
        dict(
            examples=len(y),
            roofs=[v[0] for v in items],
            source=fit.old.sha(Path(__file__)),
            weights=fit.old.sha(dest),
            parent=fit.old.sha(crest.FINAL / "seal.json"),
        ),
    )
    print(
        "Trained relative side selection", len(y), "pairs", len(items), "separate roofs", flush=True
    )


@lru_cache(maxsize=1)
def weights():
    d = crest.read(FINAL / "training.json")
    p = FINAL / "weights.npz"
    if (
        d["weights"] != fit.old.sha(p)
        or d["source"] != fit.old.sha(Path(__file__))
        or d["parent"] != fit.old.sha(crest.FINAL / "seal.json")
    ):
        raise ValueError("Pair selection is unsealed")
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def ranking(x, incumbent, raw):
    w = weights()
    z = np.clip(x / w["scale"], -6, 6)
    scores = {"previous": incumbent, "optical": raw}
    for n, coef in w.items():
        if n == "scale":
            continue
        score = z @ coef
        scores[n] = score
        scores[n + "+optical"] = score + raw
    return scores


def calibrate():
    jobs = roofs.roster()["dev"]
    with ProcessPoolExecutor(6) as pool:
        items = [
            v
            for v in pool.map(candidates, [(k, r, False) for k, r in jobs], chunksize=2)
            if v is not None
        ]
    x = np.vstack([v[1] for v in items])
    y = np.concatenate([v[2] for v in items])
    w = np.concatenate([v[3] for v in items])
    s = ranking(x, np.concatenate([v[4] for v in items]), np.concatenate([v[5] for v in items]))
    summary = {
        k: dict(correct=int(((v >= 0) == y).sum()), weighted=float(w @ ((v >= 0) == y)))
        for k, v in s.items()
    }
    chosen = max(
        summary, key=lambda k: (summary[k]["weighted"], summary[k]["correct"], k == "previous")
    )
    roofs.corpus.save(
        FINAL / "policy.json",
        dict(
            selected=chosen,
            developmentPairs=len(y),
            developmentRoofs=[v[0] for v in items],
            scores=summary,
            training=fit.old.sha(FINAL / "training.json"),
        ),
    )
    print(
        "Selected",
        chosen,
        summary[chosen],
        "of",
        len(y),
        "surveyed or locally labelled development pairs",
        flush=True,
    )


@lru_cache(maxsize=1)
def card():
    d = crest.read(FINAL / "policy.json")
    if d["training"] != fit.old.sha(FINAL / "training.json"):
        raise ValueError("Changed training beneath pair selection")
    return d["selected"]


def choose(record, r, a):
    kept = record["retained"]
    if not kept or card() == "previous":
        return dict(record, sideChoices=[])
    base = record["previous"]
    if json.loads(str(a["base"])) != base or str(a["chip"]) != record["chip"]:
        raise ValueError("Pair features use a different photograph or baseline")
    prob, same = crest.evidence(a)
    live = dict(enumerate(base))
    for e in record["edits"]:
        for i in e["replaces"]:
            del live[i]
        if e["after"] is not None:
            live[e["slot"]] = e["after"]
    removed = {e["slot"]: e for e in record["edits"] if e["action"] == "remove"}
    updated = {}
    retained = []
    decisions = []
    for held in kept:
        i = held["slot"]
        others = [model.path(q) for slot, q in live.items() if slot != i]
        contenders = [
            j
            for j in sorted(removed)
            if same[i, j]
            and j not in updated
            and not any(
                model.same_axis(model.path(base[j]), p, record["g"])
                or model.graph.conflicts(model.path(base[j]), p, record["g"])
                for p in others
            )
        ]
        if not contenders:
            retained.append(held)
            continue
        ids = np.array([i, *contenders])
        kinds = np.full(len(ids), model.KINDS.index(base[i]["kind"]))
        x = features(r, a, ids, kinds)
        advantage = ranking(x - x[0], prob[ids] - prob[i], x[:, -1] - x[0, -1])[card()]
        j = int(ids[np.argmax(advantage)])
        retained.append(dict(slot=j, line=base[j], probability=float(prob[j])))
        decisions.append(dict(previous=i, chosen=j, compared=ids.tolist()))
        if i != j:
            del live[i]
            live[j] = base[j]
            updated[j] = dict(action="remove", slot=i, replaces=[i], before=[base[i]], after=None)
    revised = [live[t] for t in sorted(live)]
    if len(revised) != len(record["revised"]):
        raise ValueError("Pair selector changed the number of drawn lines")
    return dict(
        record,
        revised=revised,
        retained=retained,
        sideChoices=decisions,
        edits=[
            updated.get(e["slot"], e) if e["action"] == "remove" else e for e in record["edits"]
        ],
    )


def predict(uid):
    r = next(z for z in roofs.corpus.records(fit.old.parent("corpus.jsonl")) if z["id"] == uid)
    original = crest.pred(uid)
    a = fit.pack("predict", r)
    d = choose(dict(original, revised=original["lines"], previous=json.loads(str(a["base"]))), r, a)
    return {
        k: d[k] for k in ("id", "chip", "g", "edits", "retained", "blocked", "sideChoices")
    } | dict(lines=d["revised"])


def new(job):
    k, r = job
    return choose(crest.new(job), r, fit.pack(k, r))


def bindings():
    return {
        k: fit.old.sha(FINAL / k)
        for k in (
            "enrollment.json",
            "training.json",
            "weights.npz",
            "policy.json",
            "drawings.jsonl",
        )
    }


def freeze():
    if crest.bindings() != crest.read(crest.FINAL / "seal.json"):
        raise ValueError("Changed earlier drawings")
    groups = roofs.roster()
    ix = {
        r["id"]: (k, r)
        for k, r in groups["historic"] + groups["fresh"] + ends.new_roofs() + crest.new_roofs()
    }
    rows = []
    for item in roofs.corpus.records(crest.FINAL / "drawings.jsonl"):
        if item["retained"]:
            k, r = ix[item["id"]]
            rows.append(choose(item, r, fit.pack(k, r)))
        else:
            rows.append(dict(item, sideChoices=[]))
    with ProcessPoolExecutor(7) as pool:
        rows.extend(pool.map(new, new_roofs(), chunksize=2))
    roofs.corpus.jsonl(FINAL / "drawings.jsonl", rows)
    roofs.corpus.save(FINAL / "seal.json", bindings())
    print("Frozen independent drawings", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["enroll", "train", "calibrate", "freeze", "score", "predict"])
    p.add_argument("id", nargs="?")
    arg = p.parse_args()
    if arg.mode == "predict":
        print(json.dumps(predict(arg.id), allow_nan=False))
    elif arg.mode == "score":
        if bindings() != crest.read(FINAL / "seal.json"):
            raise ValueError("Pair test not sealed")
        crest.judge.judge_rows(roofs.corpus.records(FINAL / "drawings.jsonl"), FINAL)
    else:
        {"enroll": enroll, "train": train, "calibrate": calibrate, "freeze": freeze}[arg.mode]()

"""Choose drawing thresholds on separate roofs, then freeze native inference before scoring."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .. import vicmap_fold_rescue as model
from . import evaluate_vicmap_long_folds as judge
from . import fit_vicmap_fold_rescue as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from . import vicmap_rescue_roofs as roofs
from . import vicmap_rescue_surface as surface
from .bench_roof_line_field import accumulated
from .vicmap_rescue_roofs import OUT, PARENT, WORK


def policies():
    out = {
        "previous": dict(limit=0, add=2.0, swap=2.0, margin=1.0, length=False, route=0.0, clean=0.0)
    }
    # Calibration compares exact final drawings, including the previous no-change option.
    for name, add, swap, margin, limit in (
        ("conservative", 0.91, 0.77, 0.16, 2),
        ("balanced", 0.80, 0.64, 0.10, 3),
        ("recovery", 0.71, 0.54, 0.07, 4),
        ("swap", 1.1, 0.49, 0.06, 3),
        ("long", 0.64, 0.52, 0.07, 2),
    ):
        for cleanup in (False, True):
            out[name + ("-screened" if cleanup else "")] = dict(
                limit=limit,
                add=add,
                swap=swap,
                margin=margin,
                length=name == "long",
                route=0.13 if cleanup else 0.0,
                clean=0.26 if cleanup else 0.0,
            )
    for name, cut in [("clean", 0.26), ("strong-clean", 0.44)]:
        out[name] = dict(out["previous"], clean=cut, route=0.13)
    return out


OPTIONS = policies()


@lru_cache(maxsize=1)
def packet_signature():
    return corpus.digest(
        "".join(
            old.sha(p)
            for p in (
                Path(__file__),
                OUT / "weights.npz",
                OUT / "surface-weights.npz",
                OUT / "training.json",
                OUT / "surface-training.json",
                PARENT / "manifest.json",
            )
        ).encode()
    )


def build_packet(a):
    base = json.loads(str(a["base"]))
    p = a["paths"]
    g = float(a["g"])
    n = len(base)
    routes = surface.scores(a)
    if not len(p):
        return dict(base=base, g=g, plans=[], prunable=[], rated=[], routes=routes)
    prob = model.graph.probabilities(fit.weights(), a["x"])
    length, _ = model.axes(p * g)
    choices = model.shortlist(p, prob, n, g)
    ranked = {(c.index, c.kind): c for c in choices}
    long = prob.copy()
    long[:, 1:] *= (0.27 + 0.73 * np.minimum(length, 18) / 18)[:, None]
    for c in model.shortlist(p, long, n, g, per_kind=16):
        if (c.index, c.kind) not in ranked:
            v = float(prob[c.index, 1 + model.KINDS.index(c.kind)])
            ranked[c.index, c.kind] = model.Choice(
                c.index, c.kind, v, v * (0.78 + 0.22 * min(length[c.index], 12) / 12)
            )
    # Examine alternatives along each existing axis. A whole-building budget can miss an entire wing.
    _, axis = model.axes(p)
    for j, b in enumerate(base):
        kind = b["kind"]
        k = 1 + model.KINDS.index(kind)
        local = (p - p[j, 0]) @ axis[j] * g
        across = abs((p.mean(1) - p[j].mean(0)) @ (axis[j, ::-1] * [-1, 1])) * g
        share = (np.minimum(length[j], local.max(1)) - np.maximum(0.0, local.min(1))) / np.maximum(
            1.0e-8, np.minimum(length[j], length)
        )
        is_near = (
            (abs(axis @ axis[j]) >= 0.982) & (share > 0.53) & (across < 0.90) & (prob[:, k] > 0.30)
        )
        inds = np.flatnonzero(is_near)
        quality = prob[:, k] * (0.5 + 0.5 * np.minimum(length, 16) / 16)
        for i in inds[np.argsort(-quality[inds], kind="stable")[:4]]:
            if (i, kind) not in ranked:
                v = float(prob[i, k])
                ranked[i, kind] = model.Choice(
                    int(i), kind, v, v * (0.78 + 0.22 * min(length[i], 12) / 12)
                )
    plans = []
    permissive = dict(limit=1, add=0.35, swap=0.35, margin=0.045)
    for c in ranked.values():
        if c.probability < 0.35:
            continue
        _, edits = model.draw(base, p, prob, [c], g, permissive)
        if edits:
            q = edits[0]
            j = q["slot"]
            margin = (
                c.probability - float(prob[j, 1 + model.KINDS.index(base[j]["kind"])])
                if j < n
                else c.probability
            )
            plans.append(
                dict(
                    q,
                    rank=c.rank,
                    score=c.probability,
                    margin=margin,
                    length=float(length[c.index]),
                )
            )
    prunable = []
    for j, b in enumerate(base):
        others = p[[i for i in range(n) if i != j]] * g
        ends = p[j] * g
        attached = bool(
            len(others)
            and (
                model.segment_dist(ends, others).min() < 0.35
                or model.segment_dist(others.reshape(-1, 2), ends[None]).min() < 0.35
            )
        )
        k = 1 + model.KINDS.index(b["kind"])
        prunable.append(dict(slot=j, kind=b["kind"], attached=attached, score=float(prob[j, k])))
    rated = [
        dict(kind=c.kind, points=p[c.index].round(5).tolist(), score=round(c.probability, 5))
        for c in ranked.values()
    ]
    return dict(base=base, g=g, plans=plans, prunable=prunable, rated=rated, routes=routes)


def packet(k, r, force=False):
    uid = r["id"]
    dest = WORK / "packets" / (uid + ".json")
    chip = roofs.source.vectors.chip(k, r)
    if dest.exists() and not force:
        doc = json.loads(dest.read_bytes())
        if doc["signature"] == packet_signature() and doc["chip"] == chip:
            return doc
    a = fit.pack(k, r)
    result = dict(build_packet(a), id=uid, chip=chip, signature=packet_signature())
    corpus.save(dest, result)
    return result


def draw(doc, policy):
    p = policy
    base = doc["base"]
    lines = list(base)
    edits = []
    touched = set()
    routes = doc["routes"]

    def key(q):
        return q["rank"] * (min(q["length"], 18) ** 0.8 if p["length"] else 1.0)

    for q in sorted(doc["plans"], key=key, reverse=True):
        if len(edits) >= p["limit"]:
            break
        b = q["after"]
        if min(routes["roof"], routes[b["kind"]]) < p["route"]:
            continue
        swap = q["action"] == "replace"
        j = q["slot"] if swap else len(lines)
        if (swap and (j in touched or q["margin"] < p["margin"])) or q["score"] < (
            p["swap"] if swap else p["add"]
        ):
            continue
        v = model.path(b)
        if any(
            model.graph.conflicts(v, model.path(lines[t]), doc["g"])
            or model.same_axis(v, model.path(lines[t]), doc["g"])
            for t in touched
            if t != j
        ):
            continue
        if swap:
            if touched and not model.keeps_junctions(
                model.path(lines[j]), v, [model.path(lines[t]) for t in touched], doc["g"]
            ):
                continue
            lines[j] = b
        else:
            lines.append(b)
        edits.append(dict(action=q["action"], slot=j, before=q["before"], after=b))
        touched.add(j)
    retired = []
    for x in doc["prunable"]:
        j = x["slot"]
        if j in touched or x["attached"] or not p["clean"] or x["score"] >= p["clean"]:
            continue
        if min(routes["roof"], routes[x["kind"]]) >= p["route"]:
            continue
        a = model.path(base[j]) * doc["g"]
        changed = np.array([model.path(lines[t]) for t in touched]).reshape(-1, 2, 2) * doc["g"]
        if len(changed) and (
            model.segment_dist(a, changed).min() < 0.35
            or model.segment_dist(changed.reshape(-1, 2), a[None]).min() < 0.35
        ):
            continue
        retired.append(j)
        edits.append(dict(action="remove", slot=j, before=base[j], after=None))
    if retired:
        lines = [q for i, q in enumerate(lines) if i not in set(retired)]
    return lines, edits


def score(marks, complete, lines, g):
    truth = {
        k: [(model.path(q) * g).tolist() for q in marks if q["kind"] == k] for k in model.KINDS
    }
    neg = [(model.path(q) * g).tolist() for q in marks if q["kind"] == "none"]
    return judge.markscores(truth, lines, g, complete, neg)


def dev(job):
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
        raise ValueError("Calibration must use development labels")
    doc = packet(k, r)
    marks = fit.field.labels(k, r)
    complete = k.startswith("ch-")
    seen = {}
    results = {}
    for n, policy in OPTIONS.items():
        lines, edits = draw(doc, policy)
        sig = json.dumps(lines, sort_keys=True)
        if sig not in seen:
            seen[sig] = score(marks, complete, lines, doc["g"])[1]
        results[n] = dict(seen[sig], changed=int(bool(edits)))
    return {"domain": "survey" if complete else "native", "id": r["id"], "scores": results}


def calibrate():
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(dev, roofs.enroll()["dev"], chunksize=2))
    totals = {
        d: {n: accumulated(r["scores"][n] for r in rows if r["domain"] == d) for n in OPTIONS}
        for d in ("native", "survey")
    }

    def utility(q, base):
        return (
            1.8 * (base["missed"] - q["missed"])
            + 0.15 * (q["coveredM"] - base["coveredM"])
            + 0.35 * (q["full"] - base["full"])
            - 0.65 * (q["confirmedFalse"] - base["confirmedFalse"])
        ) / max(1, base["marked"])

    def rank(name):
        local, foreign = [totals[d][name] for d in ("native", "survey")]
        lb, fb = [totals[d]["previous"] for d in ("native", "survey")]
        return (
            foreign["confirmedFalse"] <= fb["confirmedFalse"] and local["missed"] <= lb["missed"],
            0.22 * utility(local, lb) + 0.78 * utility(foreign, fb),
        )

    selected = max(OPTIONS, key=rank)
    corpus.save(
        OUT / "policy.json",
        dict(
            selected=selected,
            options=OPTIONS,
            totals=totals,
            ranking={k: list(rank(k)) for k in OPTIONS},
            source=old.sha(Path(__file__)),
            data=old.sha(OUT / "enrollment.json"),
            weights=packet_signature(),
        ),
    )
    print("Selected", selected, {k: v[selected] for k, v in totals.items()}, flush=True)


@lru_cache(maxsize=1)
def card():
    cfg = json.loads((OUT / "policy.json").read_bytes())
    if (
        cfg["source"] != old.sha(Path(__file__))
        or cfg["weights"] != packet_signature()
        or cfg["data"] != old.sha(OUT / "enrollment.json")
    ):
        raise ValueError("Changed inference or split")
    return cfg


def blind(job):
    cv2.setNumThreads(1)
    k, r = job
    r = sources.survey_row(r)
    doc = packet(k, r)
    cfg = card()
    lines, edits = draw(doc, cfg["options"][cfg["selected"]])
    raw = roofs.source.input_for(k, r)
    return dict(
        id=r["id"],
        role=k,
        chip=doc["chip"],
        g=doc["g"],
        swiss=raw["swiss"],
        vicmap=raw["vicmap"],
        previous=doc["base"],
        revised=lines,
        edits=edits,
        ranked=doc["rated"] if k == "human" else [],
    )


def bound():
    return {
        p: old.sha(OUT / p)
        for p in (
            "enrollment.json",
            "weights.npz",
            "surface-weights.npz",
            "training.json",
            "surface-training.json",
            "policy.json",
            "drawings.jsonl",
        )
    }


def freeze():
    groups = roofs.enroll()
    jobs = groups["historic"] + groups["fresh"]
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(blind, jobs, chunksize=2))
    corpus.jsonl(OUT / "drawings.jsonl", rows)
    corpus.save(OUT / "seal.json", bound())
    print("Frozen", len(rows), "final roof drawings", flush=True)


def predict(uid):
    r = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid)
    raw = roofs.source.sources.inference_inputs("predict", r)
    previous = roofs.parent_model.predict(uid)
    if previous["chip"] != raw["chip"]:
        raise ValueError("Parent in a different photograph")
    a = fit.pack("predict", r, raw=raw, base=previous["lines"])
    doc = build_packet(a)
    cfg = card()
    lines, edits = draw(doc, cfg["options"][cfg["selected"]])
    return dict(id=uid, chip=raw["chip"], g=doc["g"], lines=lines, edits=edits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibrate", "freeze", "predict"])
    parser.add_argument("id", nargs="?")
    args = parser.parse_args()
    if args.mode == "predict":
        print(json.dumps(predict(args.id), allow_nan=False))
    else:
        {"calibrate": calibrate, "freeze": freeze}[args.mode]()

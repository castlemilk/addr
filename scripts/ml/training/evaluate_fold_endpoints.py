"""Replay v14, v15 and the frozen endpoint verifier on identical physical roofs and references."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely.geometry import Polygon

from .. import roof_fold_endpoints as model
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from . import prepare_parallel_folds as earlier
from .batch_valley_network import link
from .calibrate_fold_endpoints import measure
from .evaluate_parallel_folds import inspect_edits
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import DEV, REPORT, WORK, iterator, jobs
from .fit_parallel_folds import controls
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compact, compressed, saved
from .score_parallel_folds import scored

STAGES = ("v14", "v15", "v16")
TIERS = ("automatic", "review")
KINDS = model.previous.KINDS
PREVIOUS = earlier.REPORT


def release():
    return model.registered(
        model.REGISTRATION.read_bytes(), model.previous.REGISTRATION.read_bytes()
    )


def versions(photo, roof, g, old):
    card, w = release()
    parent = model.previous.registered(
        model.previous.REGISTRATION.read_bytes(), model.previous.parent.REGISTRATION.read_bytes()
    )
    prior = model.previous.refine(photo, roof, g, old, *parent)
    new = model.refine(photo, roof, g, old, card["policy"], w, parent)
    for t, b in layers(old).items():
        for version in (prior, new):
            inspect_edits(b, layers(version)[t])
    return dict(v14=old, v15=prior, v16=new)


def compare(v, refs, roof, g, complete, clf, stages=STAGES):
    out = {}
    cache = {}
    for t in TIERS:
        outcomes = {}
        drawings = {s: layers(v[s])[t] for s in stages}
        for s, layer in drawings.items():
            outcomes[s] = scored(refs, layer["lines"], roof, g, complete, clf, cache)
        ks = {}
        for k in KINDS:
            matched = {s: a[k][1] for s, a in outcomes.items()}
            ks[k] = {s: outcomes[s][k][0] for s in stages}
            ks[k].update(
                lostV15=sorted(matched["v14"] - matched["v15"]),
                restored=sorted((matched["v14"] - matched["v15"]) & matched[stages[-1]]),
                lostVs14=sorted(matched["v14"] - matched[stages[-1]]),
                lostVs15=sorted(matched["v15"] - matched[stages[-1]]),
                gainedVs15=sorted(matched[stages[-1]] - matched["v15"]),
            )
        out[t] = dict(
            **ks,
            closePairs={
                s: sum(1 for _ in model.previous.bands(layer, g)) for s, layer in drawings.items()
            },
            decisions={s: drawings[s]["parallelResolutions"] for s in stages[1:]},
        )
    return out


def totals(rows, stages=STAGES):
    result = {}
    for t in TIERS:
        data = {}
        for k in KINDS:
            data[k] = {}
            for s in stages:
                c = Counter()
                for r in rows:
                    c.update(r[t][k][s])
                data[k][s] = {key: round(value, 6) for key, value in c.items()}
            for f in ("lostV15", "restored", "lostVs14", "lostVs15", "gainedVs15"):
                data[k][f] = sum(len(r[t][k][f]) for r in rows)
        data["closePairs"] = {s: sum(r[t]["closePairs"][s] for r in rows) for s in stages}
        data["withdrawals"] = {s: sum(len(r[t]["decisions"][s]) for r in rows) for s in stages[1:]}
        result[t] = data
    return result


def evaluate_area(arg):
    split, job = arg
    cv2.setNumThreads(1)
    card, w = release()
    parent = model.previous.registered(
        model.previous.REGISTRATION.read_bytes(), model.previous.parent.REGISTRATION.read_bytes()
    )
    rows = []
    for uid, photo, roof, g, refs, clf, base in iterator(split, job):
        v = versions(photo, roof, g, base)
        n = damage = 0
        if clf is None:
            frame = model.Aerial(photo, roof, g)
            graph, pairs, real = controls(frame, refs)
            n = len(real)
            prev, xx = measure(frame, graph, pairs, parent)
            after = model.decide(graph, pairs, prev, model.infer(xx, w), xx, card["policy"])
            removed = {r["withdrawn"] for r in after["parallelResolutions"]}
            damage = sum(any(graph["lines"][i]["id"] in removed for i in p) for p in real)
        city, ident = case_keys(job, [uid])[0]
        rows.append(
            dict(
                id=ident,
                region=city,
                split=split,
                area=job,
                surveyPairs=n,
                surveyLost=damage,
                **compare(v, refs, roof, g, clf is None, clf),
            )
        )
    print(split, job[0], len(rows), flush=True)
    return rows


def regional(workers):
    registration = digest(model.REGISTRATION)
    previous = read(PREVIOUS / "held-out.json")
    path = PREVIOUS / "held-out-roofs.json.gz"
    if previous["registration"] != digest(model.previous.REGISTRATION) or previous[
        "ledger"
    ] != digest(path):
        raise ValueError("The earlier held-out release changed")
    old = {(r["region"], r["id"]): r for r in saved(path)}
    dev = {tuple(x) for x in read(WORK / "fit.json")["ids"]}
    val = set(map(tuple, read(DEV / "dev-ids.json")["validation"]))
    for job in jobs("validation"):
        b = saved(WORK / "validation" / ("-".join(job) + ".json.gz"))
        val.update(tuple(r["id"]) for r in b["rows"])
    card, _ = release()

    def identity(ids):
        return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()

    if identity(dev) != card["trainIds"] or identity(val) != card["validation"]["ids"] or val & dev:
        raise ValueError("Training or validation roster differs")
    cases = [(s, j) for s in ("regression", "additional", "confirmation") for j in jobs(s)]
    cv2.setNumThreads(1)
    if workers == 1:
        rows = [r for job in cases for r in evaluate_area(job)]
    else:
        with ProcessPoolExecutor(workers) as p:
            rows = [r for batch in p.map(evaluate_area, cases) for r in batch]
    used = set()
    for r in rows:
        k = (r["region"], r["id"])
        if k in used or k in dev or k in val:
            raise ValueError("Repeated physical test roof")
        used.add(k)
        if r["split"] == "confirmation":
            if k in old:
                raise ValueError("Fresh roof in previous comparison")
            continue
        b = old.pop(k)
        if b["area"] != list(r["area"]) or b["split"] != r["split"]:
            raise ValueError("Earlier imagery split changed")
        for t in TIERS:
            for kind in KINDS:
                for stage, side in (("v14", "before"), ("v15", "after")):
                    a = r[t][kind][stage]
                    baseline = b[t][kind][side]
                    if a.keys() != baseline.keys() or any(
                        abs(a[key] - val) > 0.00012 for key, val in baseline.items()
                    ):
                        raise ValueError(f"Earlier per-roof measurements differ on {k}/{kind}")
            if (
                r[t]["decisions"]["v15"] != b[t]["withdrawals"]
                or r[t]["closePairs"]["v15"] != b[t]["closePairs"]["after"]
            ):
                raise ValueError("Earlier withdrawals differ")
    if old or digest(model.REGISTRATION) != registration:
        raise ValueError("Incomplete or changed regional replay")
    ledger = REPORT / "held-out-roofs.json.gz"
    compressed(ledger, rows)
    result = dict(
        registration=registration, previous=previous["ledger"], ledger=digest(ledger), sets={}
    )
    for name, test in (
        ("previous", [r for r in rows if r["split"] != "confirmation"]),
        ("fresh", [r for r in rows if r["split"] == "confirmation"]),
    ):
        result["sets"][name] = dict(
            roofs=len(test),
            totals=totals(test),
            surveyPairs=sum(r["surveyPairs"] for r in test),
            surveyLost=sum(r["surveyLost"] for r in test),
            regions={
                city: totals([r for r in test if r["region"] == city])
                for city in sorted({r["region"] for r in test})
            },
        )
    atomic_json(REPORT / "held-out.json", result)
    print(
        "Completed",
        [(k, v["roofs"], v["totals"]["review"]["closePairs"]) for k, v in result["sets"].items()],
        flush=True,
    )


def local(
    predictor=versions,
    stages=STAGES,
    destination=REPORT,
    registration=model.REGISTRATION,
    drawing="endpoints",
):
    destination.mkdir(parents=True, exist_ok=True)
    signed = read(PREVIOUS / "human-edits.json")
    if signed["registration"] != digest(model.previous.REGISTRATION):
        raise ValueError("Earlier signed model changed")
    rows = []
    for r in signed["roofs"]:
        directory = Path("data/scenes") / r["scene"]
        s = read(directory / "latest.json")
        obj = next(o for o in s["objects"] if o["id"] == r["object"])
        if s["image_sha256"] != r["source"] or digest(directory / "review.json") != r["signed"]:
            raise ValueError("Signed reference or photo changed")
        photo = scenes.read_source(directory, s)
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = scenes.grid(s)[1]
        base = model.previous.parent.predict(photo, roof, g)
        v = predictor(photo, roof, g, base)
        if v["v14"] != r["before"] or v["v15"] != r["after"]:
            raise ValueError("The previous local scene cannot be replayed")
        rows.append(
            dict(
                scene=r["scene"],
                object=r["object"],
                address=r["address"],
                source=r["source"],
                signed=r["signed"],
                complete=r["complete"],
                refs=r["refs"],
                **{stages[-1]: v[stages[-1]]},
                **compare(v, r["refs"], roof, g, r["complete"], None, stages),
            )
        )
    atomic_json(
        destination / "human-edits.json",
        dict(registration=digest(registration), roofs=rows, totals=totals(rows, stages)),
    )
    queue = read(REPORT / "pair-reviews.json")
    if queue["queue"] != digest(PREVIOUS / "next-human-checks.csv"):
        raise ValueError("The flagged queue changed")
    archive = earlier.BASE / "mooroolbark-drawings.json.gz"
    expected = read(earlier.BASE / "mooroolbark.json")
    if digest(archive) != expected["drawingsSha256"]:
        raise ValueError("The earlier local drawing changed")
    source = {(r["scene"], r["object"]): r for r in saved(archive)["items"]}
    result = []
    for q in queue["roofs"]:
        r = source[q["scene"], q["object"]]
        directory = Path("data/scenes") / r["scene"]
        s = read(directory / "latest.json")
        obj = next(o for o in s["objects"] if o["id"] == r["object"])
        photo = scenes.read_source(directory, s)
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = scenes.grid(s)[1]
        if (r["photo"], r["signature"], g) != (
            s["image_sha256"],
            s["model_signature"],
            q["gsd"],
        ) or r["photo"] != q["source"]:
            raise ValueError("A flagged original changed")
        base = {**compact(r["automatic"]), "reviewCrests": compact(r["review"])}
        v = predictor(photo, roof, g, base)
        states = {}
        for stage in stages:
            layer = v[stage]["reviewCrests"]
            axes = {f["id"]: f for f in layer["lines"]}
            survived = [
                i
                for i, (id, p) in enumerate(zip(q["lines"], q["points"], strict=True))
                if id in axes
            ]
            if any(axes[q["lines"][i]]["points"] != q["points"][i] for i in survived):
                raise ValueError("Reviewed pixels changed")
            states[stage] = {(): "neither", (0,): "A", (1,): "B", (0, 1): "both"}[tuple(survived)]
        if states["v15"] != "both":
            raise ValueError("Pair was previously resolved")
        result.append(
            dict(
                **q,
                states=states,
                openDrawing=link(q["scene"], q["object"], model=drawing),
                **{stages[-1]: v[stages[-1]]["reviewCrests"]},
            )
        )
    atomic_json(
        destination / "flagged-results.json",
        dict(registration=digest(registration), originalQueue=queue["queue"], roofs=result),
    )
    print("Flagged", [(r["address"], r["states"][stages[-1]]) for r in result], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("local", "regional"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "local":
        local()
    else:
        regional(args.workers)

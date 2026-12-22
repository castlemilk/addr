"""Calibrate competing staggered ridges, then draw from pixels and a frozen graph without reference marks."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import vicmap_ridge_overlap as model
from .. import vicmap_ridge_stops as station
from . import draw_vicmap_ridge_stops as pilot
from . import fit_vicmap_ridge_overlap as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .fit_mooroolbark_vicmap import seed
from .fit_vicmap_ridge_stops import OUT, PARENT

OPTIONS = {
    s + "-" + str(round(t * 100)): (s, t)
    for s in ("replacement", "native")
    for t in (0.2, 0.45, 0.65)
}
OPTIONS["control"] = ("replacement", 2.0)


def fresh():
    fits, dev, history, pilotset = pilot.roster()
    used = {r["id"] for group in (fits, dev, history, pilotset) for _, r in group}
    cells = {r["spatialGroup"] for _, r in pilotset}
    candidates = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in used
        and sources.viable(r)
    ]
    selected = []
    for c in sorted(cells):
        ordered = sorted(
            (r for r in candidates if r["spatialGroup"] == c),
            key=lambda r: seed("late-staggered-confirmation/" + r["id"]),
        )
        selected.extend(("ch-overlap-fresh", sources.survey_row(r)) for r in ordered[:20])
    return selected


def enroll():
    rows = fresh()
    path = OUT / "additional-roofs.json"
    value = [dict(id=r["id"], chip=pilot.first.chip(k, r), cell=r["spatialGroup"]) for k, r in rows]
    if path.exists() and json.loads(path.read_bytes()) != value:
        raise ValueError("Changed second confirmation roster")
    corpus.save(path, value)
    pilot.first.make_maps(rows)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(sources.sources, rows))
    print("Additional untouched roof IDs", len(rows), flush=True)


def observation(k, r, base):
    im, roof, g = field.photo_roof(k, r)
    frame = station.StopPhoto(im, roof, g)
    return frame, model.proposals(frame, base, fit.observed.FIRST(), fit.weights())


def dev(job):
    cv2.setNumThreads(1)
    k, r = job
    _, base = pilot.baseline(k, r)
    frame, h = observation(k, r, base)
    marks = field.labels(k, r)
    cache = {}
    table = {}
    controlled = fit.data(k, r, False)
    for name, opt in OPTIONS.items():
        ls, ed = model.draw(frame, base, h, *opt)
        key = json.dumps(ls, sort_keys=True)
        if key not in cache:
            m, _ = pilot.grading.grade(marks, ls, frame.g, k.startswith("ch-"))
            err, n = pilot.endpoints(marks, ls, frame.g)
            cache[key] = dict(m, tipError=err, tips=n)
        table[name] = dict(
            cache[key],
            changed=len(ed),
            probeN=0,
            probeBase=0.0,
            probeError=0.0,
            empiricalN=0,
            empiricalBase=0.0,
            empiricalError=0.0,
        )
        if controlled:
            _, x, y, _, tags, common = controlled
            pred = np.clip(station.endpoint_score(fit.weights(), x), 0, 1)
            pred = np.where((pred >= opt[1]) & (pred * common >= 0.30), pred, 0)
            e = np.abs(y - pred) * common
            real = np.array(tags) == "observed model pair"
            table[name].update(
                probeN=len(y),
                probeBase=float((y * common).sum()),
                probeError=float(e.sum()),
                empiricalN=int(real.sum()),
                empiricalBase=float((y[real] * common[real]).sum()),
                empiricalError=float(e[real].sum()),
            )
    return k, table


def calibrate():
    jobs = pilot.roster()[1]
    tables = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(6) as pool:
        for k, rows in pool.map(dev, jobs, chunksize=2):
            tag = "survey" if k.startswith("ch-") else "local"
            for n, m in rows.items():
                tables[tag][n].update(m)

    def gain(n):
        value = 0.0
        for tag, w in [("survey", 0.6), ("local", 0.4)]:
            b, m = tables[tag]["control"], tables[tag][n]
            value += w * (
                (
                    1.5 * (b["missed"] - m["missed"])
                    - 1.5 * (m["confirmedFalse"] - b["confirmedFalse"])
                    + (m["coveredM"] - b["coveredM"]) / 4.0
                    + 0.45 * (b["tipError"] - m["tipError"])
                )
                / max(1, b["marked"])
                + 0.17 * (m["probeBase"] - m["probeError"]) / max(1, m["probeN"])
                + 0.22 * (m["empiricalBase"] - m["empiricalError"]) / max(1, m["empiricalN"])
            )
        return value

    utility = {n: gain(n) for n in OPTIONS}
    # On otherwise equal evidence prefer edits to a freshly recovered optical span, leaving older roof geometry alone.
    chosen = max(
        OPTIONS, key=lambda n: (round(utility[n], 8), n.startswith("replacement"), OPTIONS[n][1])
    )
    corpus.save(
        OUT / "overlap-calibration.json",
        dict(
            selected=chosen,
            options=OPTIONS,
            utilities=utility,
            metrics=tables,
            weights=old.sha(OUT / "overlap-weights.npz"),
            recipe=old.sha(Path(__file__)),
        ),
    )
    print("Overlap policy", chosen, utility, flush=True)


def card():
    c = json.loads((OUT / "overlap-calibration.json").read_bytes())
    if c["recipe"] != old.sha(Path(__file__)) or c["weights"] != old.sha(
        OUT / "overlap-weights.npz"
    ):
        raise ValueError("Changed overlap calibration")
    return c


def render(k, r, base):
    f, h = observation(k, r, base)
    c = card()
    return model.draw(f, base, h, *c["options"][c["selected"]])


def blind(job):
    cv2.setNumThreads(1)
    k, r, base = job
    if any(s in r for s in ("internalLines", "apexes", "faces")):
        raise ValueError("Survey truth reached inference")
    extra = base is None
    d = sources.load(r["id"])
    if d["role"] != k or d["chip"] != pilot.first.chip(k, r):
        raise ValueError("Wrong source photo")
    if extra:
        _, base = pilot.baseline(k, r)
    lines, ed = render(k, r, base)
    row = dict(
        id=r["id"],
        role=k,
        g=d["g"],
        chip=d["chip"],
        arm="overlap-stops",
        lines=lines,
        edits=ed,
        added=[],
    )
    rows = [row]
    if extra:
        for arm, ls in [("swiss", d["swiss"]), ("vicmap", d["vicmap"]), ("vicmap-checked", base)]:
            rows.append(dict(row, arm=arm, lines=ls, edits=[]))
        im, roof, g = field.photo_roof(k, r)
        ls, added, changes = pilot.output(im, roof, g, base, d["proposals"])
        rows.append(dict(row, arm="ridge-stops", lines=ls, added=added, edits=changes))
    return rows


def bound():
    return {
        k: old.sha(p)
        for k, p in dict(
            drawing=OUT / "overlap-drawings.jsonl",
            recipe=Path(__file__),
            model=Path(model.__file__),
            weights=OUT / "overlap-weights.npz",
            training=OUT / "overlap-training.json",
            calibration=OUT / "overlap-calibration.json",
            additional=OUT / "additional-roofs.json",
            roster=OUT / "enrollment.json",
            parent=sources.bound(PARENT, "checked-drawings.jsonl"),
            pilot=OUT / "seal.json",
        ).items()
    }


def freeze():
    _, dev, history, pilotset = pilot.roster()
    rows = history + pilotset
    unseen = fresh()
    if [r["id"] for k, r in unseen] != [
        v["id"] for v in json.loads((OUT / "additional-roofs.json").read_bytes())
    ]:
        raise ValueError("Fresh identities changed")
    training = set(json.loads((OUT / "overlap-training.json").read_bytes())["roofs"])
    if training & {r["id"] for _, r in dev + rows + unseen}:
        raise ValueError("Split overlap")
    prev = {
        r["id"]: r["lines"]
        for r in corpus.records(sources.bound(PARENT, "checked-drawings.jsonl"))
        if r["arm"] == "vicmap-checked"
    }
    prev.update(
        {
            r["id"]: r["lines"]
            for r in corpus.records(OUT / "drawings.jsonl")
            if r["arm"] == "vicmap-checked"
        }
    )
    jobs = [(k, sources.survey_row(r), prev[r["id"]]) for k, r in rows] + [
        (k, r, None) for k, r in unseen
    ]
    with ProcessPoolExecutor(6) as pool:
        groups = [r for group in pool.map(blind, jobs, chunksize=2) for r in group]
    corpus.jsonl(OUT / "overlap-drawings.jsonl", groups)
    corpus.save(OUT / "overlap-seal.json", bound())
    print("Frozen overlap confirmation", len(jobs), flush=True)


def predict(uid):
    base = pilot.previous.predict(uid, "vicmap")
    r = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid)
    ls, ed = render("predict", r, base["lines"])
    return dict(id=uid, chip=base["chip"], g=base["g"], arm="overlap-stops", lines=ls, edits=ed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["enroll", "calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    args = p.parse_args()
    if args.mode == "predict":
        print(json.dumps(predict(args.id), allow_nan=False))
    else:
        dict(enroll=enroll, calibrate=calibrate, freeze=freeze)[args.mode]()

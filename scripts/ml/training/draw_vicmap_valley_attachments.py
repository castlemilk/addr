"""Calibrate a second, image-based attachment decision and confirm it on additional untouched roofs."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import vicmap_valley_attachments as model
from . import draw_vicmap_valley_conflicts as pilot
from . import fit_vicmap_valley_attachments as fit
from . import fit_vicmap_valley_conflicts as first_fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from . import vicmap_valley_alternates as alternates
from . import vicmap_valley_attachment_data as additional
from . import vicmap_valley_conflict_data as data
from .fit_mooroolbark_vicmap import seed
from .vicmap_valley_conflict_data import OUT


def policies():
    options = {"control": dict(support=1.1, optical=1.1, loss=0.0, variants=[], levels=[])}
    for bank, levels in [
        ("shortlist", ["strict", "span", "long"]),
        ("all", ["strict", "span", "long", "reserve"]),
    ]:
        for mode, variants in [
            ("optical", ["optical"]),
            ("eave", ["optical", "corner", "edge"]),
            ("corner", ["corner", "edge"]),
        ]:
            for name, s, loss, optical in [
                ("agreement", 0.15, 0.45, 0.48),
                ("visible", 0.35, 0.26, 0.44),
                ("clear", 0.58, 0.18, 0.53),
                ("strong", 0.73, 0.10, 0.58),
            ]:
                options["-".join((bank, mode, name))] = dict(
                    support=s, optical=optical, loss=loss, variants=variants, levels=levels
                )
    return options


OPTIONS = policies()


def inputs(k, r, raw):
    im, roof, g = field.photo_roof(k, r)
    frame = model.ReturnPhoto(im, roof, g)
    proposals = raw["proposals"] + alternates.candidates(k, r, raw)
    prev = raw["previous"]
    events = model.conflict.conflicts(prev, proposals, g)
    ranked = model.conflict.propose(frame, prev, proposals, pilot.fit.weights()) if events else []
    first = pilot.card()
    lines, edits = model.conflict.draw(frame, prev, ranked, first["options"][first["selected"]])
    if edits:
        events = model.conflict.conflicts(lines, proposals, g)
    return frame, lines, edits, events


def dev(job):
    cv2.setNumThreads(1)
    k, r = job
    raw = data.input_for(k, r)
    frame, baseline, _, events = inputs(k, r, raw)
    marks = field.labels(k, r)
    targets = first_fit.Targets(marks, frame.g, k.startswith("ch-"))
    if not k.startswith("ch-") and k != "tune":
        raise ValueError("Native confirmation geometry arrived in calibration")
    scenarios = [(baseline, events, "observed")]
    rng = np.random.default_rng(seed("independent-return-development/" + r["id"]))
    scenarios.extend(first_fit.observations(marks, frame, rng, False))
    packets = []
    for base, es, source in scenarios:
        choices = model.options(frame, base, es, fit.weights())
        packets.append((base, choices, source))
    out = {}
    cache = {}
    for n, p in OPTIONS.items():
        counts = defaultdict(Counter)
        for base, choices, tag in packets:
            ls, ed = model.apply(frame, base, choices, p)
            tag = "actual" if tag == "observed" else "controlled"
            if tag == "actual":
                key = json.dumps(ls, sort_keys=True)
                if key not in cache:
                    cache[key] = data.pilot.grading.grade(marks, ls, frame.g, k.startswith("ch-"))[
                        0
                    ]
                metrics = dict(cache[key], edits=len(ed))
            if choices:
                counts[tag]["cases"] += 1
            for e in ed:
                gain = targets.score(model.conflict.path(e["valley"]), "valley") - targets.score(
                    model.conflict.path(e["duplicate"]), "valley"
                )
                counts[tag].update(
                    utility=gain, moved=1, better=int(gain > 0.10), worse=int(gain < -0.10)
                )
        out[n] = dict(metrics=metrics, counts=counts)
    return k, out


def calibrate():
    jobs = data.enrollment()["dev"] + additional.extra()[0]
    metrics = defaultdict(lambda: defaultdict(Counter))
    details = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    with ProcessPoolExecutor(7) as pool:
        for k, v in pool.map(dev, jobs, chunksize=2):
            domain = "survey" if k.startswith("ch-") else "native"
            for n, one in v.items():
                metrics[domain][n].update(one["metrics"])
                for tag, s in one["counts"].items():
                    details[domain][n][tag].update(s)

    def value(n):
        total = 0.0
        for k, w in [("survey", 0.60), ("native", 0.40)]:
            a = metrics[k][n]
            b = metrics[k]["control"]
            real = details[k][n]["actual"]
            test = details[k][n]["controlled"]
            total += w * (
                (
                    1.6 * (b["missed"] - a["missed"])
                    + 1.7 * (b["confirmedFalse"] - a["confirmedFalse"])
                    + 0.40 * (a["full"] - b["full"])
                    + (a["coveredM"] - b["coveredM"]) / 3.5
                )
                / max(3, real["cases"])
                + 0.45 * real["utility"] / max(3, real["cases"])
                + 0.62 * test["utility"] / max(4, test["cases"])
            )
        return total

    values = {n: value(n) for n in OPTIONS}
    chosen = max(
        OPTIONS,
        key=lambda n: (
            round(values[n], 9),
            OPTIONS[n]["support"],
            len(OPTIONS[n]["levels"]) == 3,
            len(OPTIONS[n]["variants"]) == 1,
        ),
    )
    corpus.save(
        OUT / "attachment-policy.json",
        dict(
            selected=chosen,
            utilities=values,
            options=OPTIONS,
            metrics=metrics,
            probes=details,
            developmentRoofs=len(jobs),
            weights=old.sha(OUT / "attachment-weights.npz"),
            firstPolicy=old.sha(OUT / "policy.json"),
            recipe=old.sha(Path(__file__)),
            roster=old.sha(OUT / "attachment-enrollment.json"),
        ),
    )
    print("Selected attachment", chosen, round(values[chosen], 4), flush=True)


def card():
    c = json.loads((OUT / "attachment-policy.json").read_bytes())
    if (
        c["weights"] != old.sha(OUT / "attachment-weights.npz")
        or c["recipe"] != old.sha(Path(__file__))
        or c["firstPolicy"] != old.sha(OUT / "policy.json")
        or c["roster"] != old.sha(OUT / "attachment-enrollment.json")
    ):
        raise ValueError("Changed valley attachment policy")
    return c


def render(k, r, raw):
    f, base, old_edits, events = inputs(k, r, raw)
    choices = model.options(f, base, events, fit.weights())
    c = card()
    ls, ed = model.apply(f, base, choices, c["options"][c["selected"]])
    return dict(
        lines=ls,
        edits=old_edits + ed,
        attachmentOpportunities=len({(q.event.cross, q.event.duplicate) for q in choices}),
    )


def blind(job):
    k, r, extra = job
    cv2.setNumThreads(1)
    if any(key in r for key in ("internalLines", "faces", "apexes")):
        raise ValueError("Test labels in inference")
    raw = data.input_for(k, r)
    result = render(k, r, raw)
    common = dict(id=r["id"], role=k, g=raw["g"], chip=raw["chip"])
    rows = [dict(common, arm="attachment", **result)]
    if extra:
        rows.extend(
            dict(common, arm=a, lines=raw[a], edits=[]) for a in ("swiss", "vicmap", "previous")
        )
        rows.append(dict(common, arm="joint", **pilot.render(k, r, raw)))
    return rows


def bindings():
    return {
        k: old.sha(p)
        for k, p in dict(
            first=OUT / "seal.json",
            drawings=OUT / "attachment-drawings.jsonl",
            weights=OUT / "attachment-weights.npz",
            training=OUT / "attachment-training.json",
            policy=OUT / "attachment-policy.json",
            roster=OUT / "attachment-enrollment.json",
            engine=Path(model.__file__),
            trainer=Path(fit.__file__),
            recipe=Path(__file__),
            additional=Path(additional.__file__),
        ).items()
    }


def freeze():
    if pilot.bindings() != json.loads((OUT / "seal.json").read_bytes()):
        raise ValueError("First trial has changed")
    stage = data.enrollment()
    moredev, new = additional.extra()
    checks = stage["check"] + stage["fresh"]
    jobs = [(k, sources.survey_row(r), False) for k, r in checks] + [(k, r, True) for k, r in new]
    trainids = set(json.loads((OUT / "attachment-training.json").read_bytes())["roofs"])
    blocked = trainids | {r["id"] for k, r in moredev + stage["dev"]}
    if blocked & {r["id"] for k, r, _ in jobs}:
        raise ValueError("Judge shares training or calibration roofs")
    with ProcessPoolExecutor(7) as pool:
        rows = [r for group in pool.map(blind, jobs, chunksize=2) for r in group]
    corpus.jsonl(OUT / "attachment-drawings.jsonl", rows)
    corpus.save(OUT / "attachment-seal.json", bindings())
    print("Frozen", len(jobs), "final roofs", flush=True)


def predict(uid):
    r = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid)
    d = sources.inference_inputs("predict", r)
    previous = data.parent_model.predict(uid)
    if previous["chip"] != d["chip"]:
        raise ValueError("Different image at native entry point")
    raw = dict(d, previous=previous["lines"])
    return dict(id=uid, arm="attachment", g=d["g"], chip=d["chip"], **render("predict", r, raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    args = p.parse_args()
    if args.mode == "predict":
        print(json.dumps(predict(args.id), allow_nan=False))
    else:
        {"calibrate": calibrate, "freeze": freeze}[args.mode]()

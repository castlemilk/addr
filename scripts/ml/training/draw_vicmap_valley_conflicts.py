"""Choose a learned conflict threshold on separate development roofs and freeze complete drawings."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import vicmap_valley_conflicts as model
from . import fit_vicmap_valley_conflicts as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from . import vicmap_valley_alternates as alternates
from . import vicmap_valley_conflict_data as data
from .vicmap_valley_conflict_data import OUT, PARENT


def policies():
    out = {"previous": dict(margin=10.0, optical=1.1, levels=[], preserve=True)}
    for bank, levels in [
        ("listed", ["strict", "span", "long"]),
        ("expanded", ["strict", "span", "long", "reserve"]),
    ]:
        for layout, preserve in [("retain-crossing", True), ("joint", False)]:
            for tag, m, op in [
                ("sensitive", 0.015, 0.27),
                ("balanced", 0.12, 0.42),
                ("strong", 0.27, 0.48),
                ("strict", 0.40, 0.55),
            ]:
                out["-".join((bank, layout, tag))] = dict(
                    margin=m, optical=op, levels=levels, preserve=preserve
                )
    return out


OPTIONS = policies()


def observe(k, r, control):
    im, roof, g = field.photo_roof(k, r)
    frame = model.Evidence(im, roof, g)
    pool = control["proposals"] + alternates.candidates(k, r, control)
    return frame, model.propose(frame, control["previous"], pool, fit.weights())


def development(job):
    cv2.setNumThreads(1)
    k, r = job
    before = data.input_for(k, r)
    frame, ranked = observe(k, r, before)
    marks = field.labels(k, r)
    scores = {}
    cache = {}
    base = before["previous"]
    controlled = fit.examples(job, False)[1]
    probes = []
    for x, answer, kind, actions, confidence, level in controlled:
        probes.append(
            (model.endpoint_score(fit.weights(), x), answer, kind, actions, confidence, level)
        )
    for n, opt in OPTIONS.items():
        ls, eds = model.draw(frame, base, ranked, opt)
        key = json.dumps(ls, sort_keys=True)
        if key not in cache:
            m, _ = data.pilot.grading.grade(marks, ls, frame.g, k.startswith("ch-"))
            cache[key] = m
        conditions = defaultdict(Counter)
        for estimates, y, source, actions, confidence, level in probes:
            bucket = conditions["actual" if source == "observed model conflicts" else "controlled"]
            ids = [
                i
                for i, a in enumerate(actions)
                if (not opt["preserve"] or a == "valley ends")
                and float(estimates[i]) >= opt["margin"]
            ]
            effect = 0.0
            if ids and confidence >= opt["optical"] and level in opt["levels"]:
                effect = float(y[max(ids, key=lambda i: estimates[i])])
                bucket["moved"] += 1
            bucket.update(
                cases=1, utility=effect, improved=int(effect > 0.12), harmed=int(effect < -0.12)
            )
        scores[n] = dict(metrics=dict(cache[key], edits=len(eds)), probes=conditions)
    return k, scores


def calibrate():
    sets = data.enrollment()
    totals = defaultdict(lambda: defaultdict(Counter))
    probes = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    with ProcessPoolExecutor(7) as pool:
        for k, result in pool.map(development, sets["dev"], chunksize=2):
            domain = "survey" if k.startswith("ch-") else "native"
            for n, r in result.items():
                totals[domain][n].update(r["metrics"])
                for typ, q in r["probes"].items():
                    probes[domain][n][typ].update(q)

    def value(n):
        gain = 0.0
        for domain, w in [("native", 0.45), ("survey", 0.55)]:
            before = totals[domain]["previous"]
            a = totals[domain][n]
            # Base this on complete free-running output as well as cases in which a conflict is present.
            scale = max(3, probes[domain]["previous"]["actual"]["cases"])
            gain += (
                w
                * (
                    1.4 * (before["missed"] - a["missed"])
                    - 1.6 * (a["confirmedFalse"] - before["confirmedFalse"])
                    - 1.6 * (a["markedNonfoldHits"] - before["markedNonfoldHits"])
                    + 0.25 * (a["full"] - before["full"])
                    + (a["coveredM"] - before["coveredM"]) / 4.0
                )
                / scale
            )
            for typ, mass in [("actual", 0.50), ("controlled", 0.40)]:
                c = probes[domain][n][typ]
                gain += w * mass * c["utility"] / max(1, c["cases"])
        return gain

    utilities = {n: value(n) for n in OPTIONS}
    selected = max(
        OPTIONS,
        key=lambda n: (
            round(utilities[n], 8),
            OPTIONS[n]["preserve"],
            len(OPTIONS[n]["levels"]) == 3,
            OPTIONS[n]["margin"],
        ),
    )
    corpus.save(
        OUT / "policy.json",
        dict(
            selected=selected,
            options=OPTIONS,
            utilities=utilities,
            development=totals,
            probes=probes,
            roofs=len(sets["dev"]),
            fit=old.sha(OUT / "training.json"),
            recipe=old.sha(Path(__file__)),
            optics=old.sha(Path(alternates.__file__)),
            weights=old.sha(OUT / "conflict-weights.npz"),
        ),
    )
    print("Selected", selected, "utility", round(utilities[selected], 5), flush=True)


def card():
    c = json.loads((OUT / "policy.json").read_bytes())
    if (
        c["recipe"] != old.sha(Path(__file__))
        or c["fit"] != old.sha(OUT / "training.json")
        or c["optics"] != old.sha(Path(alternates.__file__))
        or c["weights"] != old.sha(OUT / "conflict-weights.npz")
    ):
        raise ValueError("Calibrated model changed")
    return c


def render(k, r, raw):
    frame, choices = observe(k, r, raw)
    c = card()
    lines, edits = model.draw(frame, raw["previous"], choices, c["options"][c["selected"]])
    return dict(
        lines=lines,
        edits=edits,
        legalCandidates=len(
            {(q.duplicate, q.cross, tuple(model.path(q.proposal).ravel())) for _, q, _ in choices}
        ),
    )


def blind(job):
    cv2.setNumThreads(1)
    k, r = job
    if any(q in r for q in ("internalLines", "faces", "apexes")):
        raise ValueError("Reference in blind drawing")
    raw = data.input_for(k, r)
    if raw["chip"] != data.vectors.chip(k, r):
        raise ValueError("Wrong source image")
    pred = render(k, r, raw)
    common = dict(id=r["id"], role=k, chip=raw["chip"], g=raw["g"])
    rows = [dict(common, arm="joint", **pred)]
    for arm in ("swiss", "vicmap", "previous"):
        rows.append(dict(common, arm=arm, lines=raw[arm], edits=[]))
    return rows


def bindings():
    files = dict(
        drawings=OUT / "drawings.jsonl",
        policy=OUT / "policy.json",
        weights=OUT / "conflict-weights.npz",
        fit=OUT / "training.json",
        enrollment=OUT / "enrollment.json",
        engine=Path(model.__file__),
        trainer=Path(fit.__file__),
        inputs=Path(data.__file__),
        optics=Path(alternates.__file__),
        recipe=Path(__file__),
        parent=PARENT / "manifest.json",
    )
    return {k: old.sha(v) for k, v in files.items()}


def freeze():
    sets = data.enrollment()
    jobs = [(k, sources.survey_row(r)) for k, r in sets["check"] + sets["fresh"]]
    fit_ids = set(json.loads((OUT / "training.json").read_bytes())["fitRoofs"])
    if fit_ids & {r["id"] for _, r in jobs}:
        raise ValueError("Training overlap")
    with ProcessPoolExecutor(7) as pool:
        rows = [r for group in pool.map(blind, jobs, chunksize=2) for r in group]
    corpus.jsonl(OUT / "drawings.jsonl", rows)
    corpus.save(OUT / "seal.json", bindings())
    print("Frozen", len(jobs), "complete drawings per model", flush=True)


def predict(uid):
    row = next((r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid), None)
    if row is None:
        raise ValueError("Unknown Vicmap roof")
    # Rebuild every input starting with the source photo and eave at the normal native entry point.
    prior = data.parent_model.predict(uid)
    src = sources.inference_inputs("predict", row)
    if src["chip"] != prior["chip"]:
        raise ValueError("Different image frames")
    raw = dict(src, previous=prior["lines"])
    result = render("predict", row, raw)
    return dict(id=uid, g=src["g"], chip=src["chip"], arm="joint", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibrate", "freeze", "predict"])
    parser.add_argument("id", nargs="?")
    arg = parser.parse_args()
    if arg.mode == "predict":
        print(json.dumps(predict(arg.id), allow_nan=False))
    elif arg.mode == "calibrate":
        calibrate()
    else:
        freeze()

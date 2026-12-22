"""Learn how much previously supported valley length can be traded for a better attachment."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import vicmap_valley_attachments as model
from . import draw_vicmap_valley_attachments as solver
from . import fit_vicmap_valley_conflicts as initial_fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from . import vicmap_valley_conflict_data as data
from .fit_mooroolbark_vicmap import seed
from .valley_span_metrics import measure
from .vicmap_valley_conflict_data import OUT

OPTIONS = {"unrestricted": (100.0, 1.0)}
for allowed in (0.35, 0.50, 0.80, 1.20):
    for gain in (0.08, 0.18):
        OPTIONS[f"{allowed:.2f}m-{gain:.2f}"] = (allowed, gain)


def allowed(edit, g, rule):
    if "priorSupport" not in edit:
        return True
    old_m = model.conflict.length(model.conflict.path(edit["duplicate"]), g)
    new_m = model.conflict.length(model.conflict.path(edit["valley"]), g)
    return old_m - new_m <= rule[0] or edit["support"] - edit["priorSupport"] >= rule[1]


def outcome(coords, targets, g):
    p = coords * g
    ref = targets.near(p, "valley")
    m = measure(ref.tolist(), [p.tolist()])
    return (
        1.5 * len(m["matches"])
        + 0.80 * len(m["whole"])
        + m["coveredM"] / 3.0
        + 0.25 * targets.score(coords, "valley")
    )


def packet(job):
    k, r, split = job
    if split == "fit" and k not in ("fit", "added-fit", "earlier", "ch-fit"):
        raise ValueError("Wrong fit split")
    if split == "dev" and k not in (
        "tune",
        "ch-train",
        "ch-extra",
        "ch-compound-dev",
        "ch-gate-dev",
        "ch-attachment-dev",
    ):
        raise ValueError("Wrong calibration split")
    cv2.setNumThreads(1)
    raw = data.input_for(k, r)
    frame, base, _, events = solver.inputs(k, r, raw)
    marks = field.labels(k, r)
    truth = initial_fit.Targets(marks, frame.g, k.startswith("ch-"))
    rng = np.random.default_rng(seed("measure-existing-valley/" + r["id"]))
    controls = initial_fit.observations(marks, frame, rng, split == "fit")
    cases = [(base, events, "observed"), *controls]
    c = solver.card()
    values = []
    for lines, es, typ in cases:
        choices = model.options(frame, lines, es, solver.fit.weights())
        _, ed = model.apply(frame, lines, choices, c["options"][c["selected"]])
        for e in ed:
            base_line = model.conflict.path(e["duplicate"])
            new = model.conflict.path(e["valley"])
            benefit = outcome(new, truth, frame.g) - outcome(base_line, truth, frame.g)
            values.append(
                dict(
                    id=r["id"],
                    split=split,
                    domain="survey" if k.startswith("ch-") else "native",
                    observed=typ == "observed",
                    lossM=model.conflict.length(base_line, frame.g)
                    - model.conflict.length(new, frame.g),
                    evidenceGain=e["support"] - e["priorSupport"],
                    benefit=benefit,
                )
            )
    return values


def calibrate():
    sets = data.enrollment()
    extra, _ = solver.additional.extra()
    dev = sets["dev"] + extra
    jobs = [(k, r, "fit") for k, r in sets["fit"]] + [(k, r, "dev") for k, r in dev]
    with ProcessPoolExecutor(7) as pool:
        rows = [r for batch in pool.map(packet, jobs, chunksize=2) for r in batch]
    metrics = {}
    for n, (limit, delta) in OPTIONS.items():
        by = defaultdict(Counter)
        for r in rows:
            kept = r["lossM"] <= limit or r["evidenceGain"] >= delta
            key = r["split"] + ("-observed" if r["observed"] else "-controlled")
            benefit = r["benefit"] if kept else 0.0
            by[key].update(
                examples=1,
                accepted=int(kept),
                utility=benefit,
                gained=int(benefit > 0.10),
                harmed=int(benefit < -0.10),
            )
        metrics[n] = by

    def value(n):
        return sum(
            w * metrics[n][key]["utility"] / max(1, metrics[n][key]["examples"])
            for key, w in (
                ("dev-observed", 0.40),
                ("dev-controlled", 0.34),
                ("fit-observed", 0.18),
                ("fit-controlled", 0.08),
            )
        )

    values = {n: value(n) for n in OPTIONS}
    chosen = max(
        OPTIONS, key=lambda n: (round(values[n], 7), -abs(OPTIONS[n][0] - 0.50), OPTIONS[n][1])
    )
    corpus.save(
        OUT / "span-policy.json",
        dict(
            selected=chosen,
            options=OPTIONS,
            utilities=values,
            metrics=metrics,
            fitRoofs=len(sets["fit"]),
            devRoofs=len(dev),
            evidence=rows,
            source=old.sha(Path(__file__)),
            prior=old.sha(OUT / "attachment-policy.json"),
        ),
    )
    print("Span protection", chosen, dict(metrics[chosen]), flush=True)


def card():
    c = json.loads((OUT / "span-policy.json").read_bytes())
    if c["source"] != old.sha(Path(__file__)) or c["prior"] != old.sha(
        OUT / "attachment-policy.json"
    ):
        raise ValueError("Changed span protection")
    return c


def protect(row, base, rule):
    lines = list(base)
    kept = []
    blocked = []
    # Reapply only accepted replacements to the control. Each should still have its original subject.
    for e in row["edits"]:
        i, j = e["duplicateIndex"], e["crossIndex"]
        if (
            lines[i] != e["duplicate"]
            or lines[j] != e["crossBefore"]
            or not allowed(e, row["g"], rule)
        ):
            blocked.append(e)
            continue
        if any(
            model.conflict.graph.conflicts(
                model.conflict.path(e["valley"]), model.conflict.path(z), row["g"]
            )
            for m, z in enumerate(lines)
            if m not in (i, j)
        ):
            blocked.append(e)
            continue
        lines[i], lines[j] = e["valley"], e["crossAfter"]
        kept.append(e)
    return dict(row, arm="guarded", lines=lines, edits=kept, spanVetoes=len(blocked))


def new_roofs():
    sets = data.roster()
    moredev, confirm = solver.additional.extra()
    enrolled = [q for group in sets.values() for q in group] + moredev + confirm
    banned = {r["id"] for _, r in enrolled}
    photos = {data.vectors.chip(k, r) for k, r in enrolled}
    cells = {r["spatialGroup"] for _, r in confirm}
    rows = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["spatialGroup"] in cells
        and r["id"] not in banned
        and r["image"]["sha256"] not in photos
        and r["source"] == "Swiss roof survey"
        and sources.viable(r)
    ]
    picked = []
    for cell in sorted(cells):
        selected = data.order(
            [r for r in rows if r["spatialGroup"] == cell], "span-veto-confirmation/"
        )[:3]
        picked.extend(("ch-span-fresh", sources.survey_row(r)) for r in selected)
    return picked


def enroll():
    rows = new_roofs()
    roster = [
        dict(id=r["id"], cell=r["spatialGroup"], chip=data.vectors.chip(k, r)) for k, r in rows
    ]
    fn = OUT / "span-enrollment.json"
    if fn.exists() and json.loads(fn.read_bytes()) != roster:
        raise ValueError("Changed last confirmation roster")
    corpus.save(fn, roster)
    data.vectors.make_maps(rows)
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(data.materialize, rows))
    print("Final untouched roofs", len(rows), flush=True)


def new(job):
    k, r = job
    group = solver.blind((k, r, True))
    prior = next(q["lines"] for q in group if q["arm"] == "previous")
    entry = next(q for q in group if q["arm"] == "attachment")
    c = card()
    return group + [protect(entry, prior, c["options"][c["selected"]])]


def bindings():
    return {
        k: old.sha(p)
        for k, p in dict(
            parent=OUT / "attachment-seal.json",
            drawings=OUT / "span-drawings.jsonl",
            policy=OUT / "span-policy.json",
            roster=OUT / "span-enrollment.json",
            recipe=Path(__file__),
        ).items()
    }


def freeze():
    if solver.bindings() != json.loads((OUT / "attachment-seal.json").read_bytes()):
        raise ValueError("Changed previous trial")
    rows = corpus.records(OUT / "drawings.jsonl") + corpus.records(
        OUT / "attachment-drawings.jsonl"
    )
    base = {q["id"]: q["lines"] for q in rows if q["arm"] == "previous"}
    c = card()
    out = [
        protect(q, base[q["id"]], c["options"][c["selected"]])
        for q in rows
        if q["arm"] == "attachment"
    ]
    jobs = new_roofs()
    if {r["id"] for _, r in jobs} & set(base):
        raise ValueError("New confirmation shares a roof")
    with ProcessPoolExecutor(6) as pool:
        out.extend(r for group in pool.map(new, jobs, chunksize=2) for r in group)
    corpus.jsonl(OUT / "span-drawings.jsonl", out)
    corpus.save(OUT / "span-seal.json", bindings())
    print("Frozen final span trial", len(base) + len(jobs), flush=True)


def predict(uid):
    baseline = data.parent_model.predict(uid)
    row = solver.predict(uid)
    if baseline["chip"] != row["chip"]:
        raise ValueError("Control in different photograph")
    c = card()
    return protect(row, baseline["lines"], c["options"][c["selected"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["enroll", "calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    args = p.parse_args()
    if args.mode == "predict":
        print(json.dumps(predict(args.id), allow_nan=False))
    else:
        {"enroll": enroll, "calibrate": calibrate, "freeze": freeze}[args.mode]()

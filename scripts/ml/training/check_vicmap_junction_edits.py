"""Require corroboration for additional branches and validate the operating point on separate roofs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import vicmap_junction_folds as graph
from . import draw_vicmap_junction_ends as trial
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .bench_roof_line_field import accumulated
from .fit_mooroolbark_vicmap import seed
from .vicmap_junction_sources import OUT

OPTIONS = {
    f"{action}-{level}": dict(action=action, margin=level / 10)
    for action in ("exchange", "supported-join")
    for level in (0, 1, 2, 3)
}


def extra():
    groups = sources.groups()
    tune_cells = {r["spatialGroup"] for k, r in groups["tune"] if k.startswith("ch-")}
    avoid = {r["id"] for group in groups.values() for _, r in group}
    fresh_cells = {r["spatialGroup"] for k, r in groups["check"] if k.startswith("ch-")}

    def pick(filename, cells, rule, amount):
        rows = [
            r
            for r in corpus.records(corpus.SURVEY / filename)
            if r["id"] not in avoid and rule(r["spatialGroup"], cells) and sources.viable(r)
        ]
        buckets = sorted(
            {r["spatialGroup"] for r in rows}, key=lambda c: seed("junction-evidence/" + c)
        )
        result = []
        for cell in buckets[:8]:
            items = sorted(
                (r for r in rows if r["spatialGroup"] == cell),
                key=lambda r: seed("extra-ends/" + r["id"]),
            )
            result.extend(items[:amount])
        return result

    tune = pick("train.jsonl", tune_cells, lambda c, n: c in n, 16)
    more = pick(
        "test.jsonl",
        fresh_cells
        | tune_cells
        | {r["spatialGroup"] for k, r in groups["fit"] if k.startswith("ch-")},
        lambda c, n: c not in n,
        8,
    )
    if {r["spatialGroup"] for r in more} & {r["spatialGroup"] for r in tune}:
        raise ValueError("Extra confirmation areas overlap development")
    return [("ch-gate-dev", r) for r in tune], [
        ("ch-additional", sources.survey_row(r)) for r in more
    ]


def prepare():
    tune, more = extra()
    enrolled = {
        key: [dict(id=r["id"], cell=r["spatialGroup"], chip=r["image"]["sha256"]) for _, r in rows]
        for key, rows in (("newDevelopment", tune), ("newConfirmation", more))
    }
    path = OUT / "additional-enrollment.json"
    if path.exists() and json.loads(path.read_bytes()) != enrolled:
        raise ValueError("Extra data enrollment changed")
    corpus.save(path, enrolled)
    rows = [(k, sources.survey_row(r)) for k, r in tune + more]
    first.make_maps(rows)
    with ProcessPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(sources.sources, rows), 1):
            if i % 40 == 0:
                print("Prepared additional", i, "/", len(rows), flush=True)
    print("Separate new development/confirmation", len(tune), len(more), flush=True)


def assess_edits(base, proposals, edits, g):
    results = []
    for e in edits:
        arms = np.array(e["arms"], bool)
        p = np.array(e["support"])
        old_line = np.asarray(e["inherited"]["points"])
        other_support = any(
            q["kind"] == e["inherited"]["kind"]
            and q["level"] == "strict"
            and graph.support.overlaps(np.asarray(q["points"]), old_line, 0.34 / g)
            for q in proposals
        )
        existing = [np.asarray(v["points"]) for v in base if v != e["inherited"]]
        attached = any(
            np.linalg.norm(v - np.asarray(e["junction"]), axis=1).min() * g < 0.48 for v in existing
        )
        change = float(p[arms].mean() - p[~arms].mean())
        results.append(
            dict(
                e,
                independentOldLine=other_support,
                additionalJoint=attached,
                supportGap=round(change, 5),
            )
        )
    return results


def accepted(e, option):
    m = np.array(e["arms"], bool).reshape(2, 2)
    p = np.array(e["support"])
    if e["proposal"]["level"] != "strict" or e["supportGap"] < option["margin"]:
        return False
    retained = m.ravel()
    if len(e["drawn"]) == 1:
        return not e["independentOldLine"] and np.min(p[retained]) >= 0.28
    if option["action"] == "exchange":
        return False
    # A bare interior change of direction needs another arm at the same node.
    if m.sum() == 2 and not e["additionalJoint"]:
        return False
    return np.min(p[retained]) >= 0.50 and np.max(p[~retained]) <= 0.36


def draw(base, edits, g, option):
    # Recheck against restored lines after filtering. Two compatible original edits can become incompatible.
    rest = list(base)
    added = []
    chosen = []
    for e in edits:
        if not accepted(e, option) or e["inherited"] not in rest:
            continue
        leftover = list(rest)
        leftover.remove(e["inherited"])
        proposed = np.array(e["drawn"][0]["points"])
        if any(graph.conflicts(proposed, np.asarray(v["points"]), g) for v in leftover + added):
            continue
        rest = leftover
        added.extend(e["drawn"])
        chosen.append(e)
    return rest + added, chosen


def options_for(k, r, base):
    d, im, roof, g = trial.inputs(k, r)
    card = trial.policy_card()
    pairs, p = trial.evidence(im, roof, g, d[base], d["proposals"])
    _, edits = trial.model.apply(d[base], pairs, p, g, card["options"][card["primary"]])
    return d, assess_edits(d[base], d["proposals"], edits, g)


def dev(job):
    k, r = job
    marks = train.labels(k, r)
    out = {}
    for b in ("vicmap", "swiss"):
        d, edits = options_for(k, r, b)
        baseline, prev = trial.grade(marks, d[b], d["g"], k.startswith("ch-"))
        scores = {"prior": dict(baseline, gained=0, lost=0)}
        cache = {}
        for name, opt in OPTIONS.items():
            lines, _ = draw(d[b], edits, d["g"], opt)
            key = json.dumps(lines, sort_keys=True)
            if key not in cache:
                m, hits = trial.grade(marks, lines, d["g"], k.startswith("ch-"))
                cache[key] = dict(m, gained=len(hits - prev), lost=len(prev - hits))
            scores[name] = cache[key]
        out[b] = scores
    return "survey" if k.startswith("ch-") else "local", out


def calibrate():
    fresh, _ = extra()
    rows = sources.groups()["tune"] + fresh
    totals = {}
    with ProcessPoolExecutor(6) as pool:
        for domain, scores in pool.map(dev, rows):
            for base, options in scores.items():
                for option, m in options.items():
                    totals.setdefault(domain + "/" + base, {}).setdefault(option, []).append(m)
    metrics = {d: {o: accumulated(rows) for o, rows in opt.items()} for d, opt in totals.items()}

    def utility(a):
        score = 0.0
        for domain, weight in (
            ("local/vicmap", 0.40),
            ("local/swiss", 0.10),
            ("survey/vicmap", 0.30),
            ("survey/swiss", 0.20),
        ):
            b = metrics[domain]["prior"]
            s = metrics[domain][a]
            score += weight * (
                (
                    1.35 * s["gained"]
                    - 1.60 * s["lost"]
                    - 0.95 * (s["confirmedFalse"] - b["confirmedFalse"])
                    - 1.4 * (s["markedNonfoldHits"] - b["markedNonfoldHits"])
                )
                / max(1, b["marked"])
                + (s["coveredM"] - b["coveredM"]) / max(1, b["markedM"])
            )
        return score

    # A strict and a more conservative operating point are identical on many dev roofs. Prefer fewer added arms on a tie.
    selected = max(
        OPTIONS,
        key=lambda a: (round(utility(a), 8), a.startswith("exchange"), OPTIONS[a]["margin"]),
    )
    corpus.save(
        OUT / "acceptance.json",
        dict(
            selected=selected,
            metrics=metrics,
            options=OPTIONS,
            utilities={a: utility(a) for a in OPTIONS},
            source=old.sha(Path(__file__)),
            first=old.sha(OUT / "seal.json"),
            roster=old.sha(OUT / "additional-enrollment.json"),
            tuneIds=sorted(r["id"] for _, r in rows),
        ),
    )
    print("Selected safeguarded policy", selected, flush=True)


def checked_card():
    card = json.loads((OUT / "acceptance.json").read_bytes())
    if (
        card["source"] != old.sha(Path(__file__))
        or card["first"] != old.sha(OUT / "seal.json")
        or card["roster"] != old.sha(OUT / "additional-enrollment.json")
    ):
        raise ValueError("Changed acceptance model")
    return card


def blind(job):
    k, r = job
    if "internalLines" in r:
        raise ValueError("Targets in blind prediction")
    card = checked_card()
    rows = []
    for b in ("swiss", "vicmap"):
        d, edits = options_for(k, r, b)
        ls, es = draw(d[b], edits, d["g"], card["options"][card["selected"]])
        info = dict(id=r["id"], role=k, chip=d["chip"], g=d["g"], base=b)
        rows.append(dict(info, arm=b + "-checked", lines=ls, edits=es))
        if k == "ch-additional":
            rows.append(dict(info, arm=b, lines=d[b], edits=[]))
    return rows


def frozen():
    return dict(
        drawings=OUT / "checked-drawings.jsonl",
        weights=OUT / "termination-weights.npz",
        acceptance=OUT / "acceptance.json",
        earlier=OUT / "seal.json",
        source=Path(__file__),
        extra=OUT / "additional-enrollment.json",
    )


def freeze():
    _, extra_checks = extra()
    check = sources.groups()["check"] + extra_checks
    if set(checked_card()["tuneIds"]) & {r["id"] for _, r in check}:
        raise ValueError("Calibration shares a confirmation roof")
    with ProcessPoolExecutor(6) as pool:
        rows = [r for group in pool.map(blind, check) for r in group]
    corpus.jsonl(OUT / "checked-drawings.jsonl", rows)
    corpus.save(OUT / "checked-seal.json", {k: old.sha(p) for k, p in frozen().items()})
    print("Frozen safeguarded drawings", len(check), flush=True)


def predict(uid, base):
    row = next((r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid), None)
    if row is None:
        raise ValueError("Unknown native roof ID")
    first.make_maps([("predict", row)])
    d = sources.inference_inputs("predict", row)
    im, roof, g = train.photo_roof("predict", row)
    pairs, p = trial.evidence(im, roof, g, d[base], d["proposals"])
    raw = trial.policy_card()
    card = checked_card()
    _, edits = trial.model.apply(d[base], pairs, p, g, raw["options"][raw["primary"]])
    ls, es = draw(
        d[base],
        assess_edits(d[base], d["proposals"], edits, g),
        g,
        card["options"][card["selected"]],
    )
    return dict(
        id=uid,
        chip=d["chip"],
        coordinates="native Vicmap chip pixels",
        g=g,
        arm=base + "-checked",
        lines=ls,
        edits=es,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "all", "predict"])
    p.add_argument("id", nargs="?")
    p.add_argument("--base", choices=["swiss", "vicmap"], default="vicmap")
    args = p.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "all":
        calibrate()
        freeze()
    else:
        if not args.id:
            p.error("A native roof identifier is required")
        print(json.dumps(predict(args.id, args.base), allow_nan=False))

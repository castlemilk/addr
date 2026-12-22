"""Select when an entire surveyed shape can be explained by two simple pitched wings."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_pitched_wings as wing
from ..scene_training import atomic_json
from . import fit_simple_valleys as fit
from . import simple_valley_roster as roster
from .prepare_parallel_folds import saved
from .valley_span_metrics import measure


def extract(job):
    _, t, _, _ = job
    tile = roster.tile_surface(t)
    out = []
    for r in saved(fit.dev.path(job))["rows"]:
        # A complete alternate surface is considered only on roofs with no established valley.
        if any(q["kind"] == "valley" for q in r["current"]["lines"]):
            continue
        view = fit.development_view(r, tile)
        if view is None:
            continue
        profile, roof, origin = view
        result = wing.propose(profile, roof)
        if result is None:
            continue
        graph, x = result
        g = r["g"]
        outcome = {}
        for kind in ("valley", "ridge", "hip"):
            tr = (np.array(r["ref"][kind]).reshape(-1, 2, 2) * g).tolist()
            preds = [
                ((np.array(q["points"]) + origin) * g).tolist()
                for q in graph["lines"]
                if q["kind"] == kind
            ]
            before = [
                (np.array(q["points"]) * g).tolist()
                for q in r["current"]["lines"]
                if q["kind"] == kind
            ]
            m, b = measure(tr, preds), measure(tr, before)
            outcome[kind] = dict(
                hits=len(m["matches"]) - len(b["matches"]),
                extra=(len(preds) - len(m["matches"])) - (len(before) - len(b["matches"])),
                coverage=m["coveredM"] - b["coveredM"],
            )
        out.append(dict(id=r["id"], x=x.tolist(), outcome=outcome))
    return job[0] == "calibration", out


def gate(x, rule):
    return (
        (x[:, 0] <= rule[0]) & (x[:, 2] >= rule[1]) & (x[:, 3] >= rule[2]) & (x[:, 16] >= rule[3])
    )


def fit_rule():
    code = fit.digest(wing.__file__) + fit.digest(fit.geometry.__file__) + fit.digest(__file__)
    cache = fit.WORK / "development-wings.json"
    if cache.is_file() and (doc := json.loads(cache.read_bytes()))["code"] == code:
        training, validation = doc["train"], doc["validation"]
    else:
        with ProcessPoolExecutor(7, initializer=roster.init) as pool:
            rows = list(pool.map(extract, fit.dev.batches()))
        training = [r for val, rows_ in rows if not val for r in rows_]
        validation = [r for val, rows_ in rows if val for r in rows_]
        atomic_json(cache, dict(code=code, train=training, validation=validation))

    def evaluate(rows, rule):
        if not rows:
            return dict(n=0, matches=0, false=0, length=0.0, ridgeHits=0)
        keep = gate(np.array([r["x"] for r in rows]), rule)
        accepted = [r["outcome"] for r, k in zip(rows, keep, strict=True) if k]
        return dict(
            n=len(accepted),
            matches=sum(r["valley"]["hits"] for r in accepted),
            false=sum(r["valley"]["extra"] for r in accepted),
            length=sum(r["valley"]["coverage"] for r in accepted),
            ridgeHits=sum(r["ridge"]["hits"] for r in accepted),
        )

    # The grouping is selected on training buildings. Validation can only admit or disable it.
    choices = []
    for error in (0.22, 0.32, 0.45, 0.6):
        for support in (0.62, 0.72, 0.82, 0.9):
            for face in (0.35, 0.55, 0.7):
                for slope in (0.35, 0.55, 0.75):
                    rule = [error, support, face, slope]
                    m = evaluate(training, rule)
                    if m["matches"] >= 2 and m["false"] <= m["matches"] and m["ridgeHits"] >= 0:
                        choices.append((m["matches"] - 1.6 * m["false"] + 0.08 * m["length"], rule))
    rule = max(choices, key=lambda pair: pair[0])[1] if choices else [-1, 1, 1, 1]
    v = evaluate(validation, rule)
    enabled = v["matches"] > 0 and v["matches"] >= v["false"] and v["ridgeHits"] >= 0
    result = dict(
        rule=rule,
        enabled=enabled,
        proposedTraining=len(training),
        proposedValidation=len(validation),
        training=evaluate(training, rule),
        validation=v,
        code=code,
    )
    atomic_json(fit.OUT / "wing-calibration.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    fit_rule()

"""Select the two-model decision on original validation roofs and surveyed close neighbours."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from shapely.geometry import shape

from .. import roof_fold_consensus as model
from ..scene_training import atomic_json
from . import calibrate_fold_endpoints as val
from . import reserve_fold_consensus as reserve
from .calibrate_parallel_folds import key, unpack
from .evaluate_roof_crests import read
from .fit_fold_endpoints import WORK, jobs
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .score_parallel_folds import delta


def operating_points():
    # The shared-end radius is in physical metres. Sweep confirmation only on development roofs.
    return [dict(confirm=c, margin=m, terminal=t, sharedEndM=0.75)
            for c, m, t in product((0.24, 0.38, 0.55, 0.72, 0.93, 1.01), (0.15, 0.25), (0.55, 0.72))]


def assess(arg):
    job, rules = arg
    endpoint = model.endpoint
    code = digest(endpoint.__file__)
    packet = saved(WORK / "validation" / ("-".join(job) + ".json.gz"))
    if packet["model"] != code or packet["parent"] != digest(model.prior.REGISTRATION):
        raise ValueError("Unexpected validation packet")
    card, w = endpoint.registered(endpoint.REGISTRATION.read_bytes(), model.prior.REGISTRATION.read_bytes())
    counts = [Counter() for _ in rules]
    ids = []
    n_controls = 0
    for row in packet["rows"]:
        ids.append(row["id"])
        n_controls += len(row["real"])
        cache = dict(roof=shape(row["roof"]), sets={}, metrics={}, labels={key(p): c for p, c in row["codes"]})
        for tier, d in row["data"].items():
            if not d["pairs"]:
                continue
            graph = row["graphs"][tier]
            pairs = [unpack(p) for p in d["pairs"]]
            xx = [np.asarray(x, dtype="f") for x in d["x"]]
            probs = endpoint.infer(xx, w)
            v15 = dict(parallelResolutions=d["v15"])
            v16 = endpoint.decide(graph, pairs, v15, probs, xx, card["policy"])
            for n, rule in enumerate(rules):
                final = model.decide(graph, pairs, v15, v16, probs, xx, row["g"], rule)
                if not final["parallelResolutions"]:
                    continue
                if tier == "controls":
                    removed = {x["withdrawn"] for x in final["parallelResolutions"]}
                    counts[n]["surveyLost"] += sum(any(graph["lines"][i]["id"] in removed for i in p) for p in row["real"])
                else:
                    counts[n].update(delta(val.scores(row, graph["lines"], cache), val.scores(row, final["lines"], cache)))
    return ids, n_controls, counts


def calibrate(workers):
    trials = [dict.fromkeys(model.GROUPS, r) for r in operating_points()]
    data = {}
    ids, controls = [], 0
    with ProcessPoolExecutor(workers) as pool:
        for job, (roofs, n, counts) in zip(jobs("validation"), pool.map(assess, [(a, trials) for a in jobs("validation")]), strict=True):
            ids.extend(roofs)
            controls += n
            place = "Fresh Bern" if job[1] == "v16-bern" else ("Bern" if job[1].endswith("bern") else "Christchurch")
            table = data.setdefault(place, [Counter() for _ in trials])
            for a, b in zip(table, counts, strict=True):
                a.update(b)
    card = read(model.endpoint.REGISTRATION)
    keyset = {tuple(a) for a in ids}
    fingerprint = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
    if len(keyset) != len(ids) or fingerprint != card["validation"]["ids"] or controls != card["validation"]["surveyPairs"]:
        raise ValueError("Unexpected validation population")
    ranking = []
    for i, p in enumerate(trials):
        regions = [v[i] for v in data.values()]
        if not val.safe(regions):
            continue
        n = Counter()
        for r in regions:
            n.update(r)
        rule = p["ridge"]
        # False positives and marked ends decide the fit. Prefer the more conservative
        # operating point when additional deletions have no measurable accuracy benefit.
        ranking.append(((n["confirmed"], -n["metres"], -n["unknown"], rule["confirm"], rule["margin"], -rule["terminal"]), i))
    if not ranking:
        raise ValueError("No operating point preserved the marked validation folds")
    _, i = max(ranking)
    final = dict(version=model.VERSION, model=digest(model.__file__), parent=digest(model.endpoint.REGISTRATION),
                 calibrationCode=digest(__file__), reservedGeography=digest(reserve.MANIFEST), policy=trials[i],
                 validation=dict(roofs=len(ids), ids=fingerprint, surveyPairs=controls, results={k: v[i] for k, v in data.items()}))
    atomic_json(model.REGISTRATION, final)
    print("Frozen", trials[i]["ridge"], final["validation"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    calibrate(p.parse_args().workers)

"""Gate the fixed disagreement policy on the same development roofs before scoring the blind tile."""

import json
from collections import Counter

import numpy as np
from shapely.geometry import shape

from .. import roof_fold_review as guard
from ..scene_training import atomic_json
from . import calibrate_fold_endpoints as validation
from . import confirm_fold_safeguard as reserve
from .calibrate_parallel_folds import key, unpack
from .fit_fold_endpoints import WORK, jobs
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .score_parallel_folds import delta


def freeze():
    con = guard.consensus
    _, (card, weights), parent = con.releases()
    counts, review, n = {}, set(), 0
    for job in jobs("validation"):
        packet = saved(WORK / "validation" / ("-".join(job) + ".json.gz"))
        if packet["model"] != digest(guard.endpoint.__file__):
            raise ValueError("Validation signals changed")
        area = (
            "Fresh Bern"
            if job[1] == "v16-bern"
            else ("Bern" if job[1].endswith("bern") else "Christchurch")
        )
        result = counts.setdefault(area, Counter())
        for r in packet["rows"]:
            review.add(tuple(r["id"]))
            n += len(r["real"])
            cache = dict(
                roof=shape(r["roof"]),
                sets={},
                metrics={},
                labels={key(p): c for p, c in r["codes"]},
            )
            for t, d in r["data"].items():
                if not d["pairs"]:
                    continue
                graph = r["graphs"][t]
                pairs = [unpack(p) for p in d["pairs"]]
                xx = [np.asarray(x, dtype="f") for x in d["x"]]
                probs = guard.endpoint.infer(xx, weights)
                v15 = dict(parallelResolutions=d["v15"])
                v16 = guard.endpoint.decide(graph, pairs, v15, probs, xx, card["policy"])
                v17 = con.decide(graph, pairs, v15, v16, probs, xx, r["g"], parent["policy"])
                evidence = {}
                for pair, x, pred in zip(pairs, xx, probs, strict=True):
                    i, j = pair.indices
                    for k, (a, b) in enumerate(((i, j), (j, i))):
                        evidence[graph["lines"][a]["id"], graph["lines"][b]["id"]] = (
                            x[k],
                            pred[k],
                            pred[1 - k],
                        )
                kept = guard.safeguard(
                    graph, v15, v16, v17, lambda a, b, table=evidence: table.get((a, b))
                )
                if t == "controls":
                    removed = {d["withdrawn"] for d in kept["parallelResolutions"]}
                    result["surveyLost"] += sum(
                        any(graph["lines"][i]["id"] in removed for i in p) for p in r["real"]
                    )
                else:
                    result.update(
                        delta(
                            validation.scores(r, graph["lines"], cache),
                            validation.scores(r, kept["lines"], cache),
                        )
                    )
    ids = guard.prior.sha(json.dumps(sorted(review)).encode())
    if (
        ids != parent["validation"]["ids"]
        or n != parent["validation"]["surveyPairs"]
        or not validation.safe(counts.values())
    ):
        raise ValueError("Disagreement safeguard failed the development check")
    card = dict(
        version=guard.VERSION,
        model=digest(guard.__file__),
        parent=digest(con.REGISTRATION),
        reservedGeography=digest(reserve.MANIFEST),
        validation=dict(roofs=len(review), ids=ids, surveyPairs=n, results=counts),
    )
    atomic_json(guard.REGISTRATION, card)
    print("Frozen", card["validation"], flush=True)


if __name__ == "__main__":
    freeze()

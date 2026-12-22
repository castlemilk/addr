"""Keep ridge identities, length, contradicted lines and physical overlaps on both drawing tiers."""

from itertools import combinations

import numpy as np

from .. import roof_height_ridges as model
from .evaluate_valley_network import layers
from .score_parallel_folds import scored
from .weak_ridge_cases import KINDS


def close_pairs(rows, g):
    return {
        tuple(sorted((a["id"], b["id"])))
        for a, b in combinations(rows, 2)
        if (a["kind"] == "ridge" or b["kind"] == "ridge")
        and model.parent.duplicate(np.array(a["points"]), np.array(b["points"]), g)
    }


def measured(c, before, after, refs, cache):
    measures = {}
    for tier, old in layers(before).items():
        new = layers(after)[tier]
        a = scored(refs, old["lines"], c.roof, c.g, False, c.classify, cache)
        b = scored(refs, new["lines"], c.roof, c.g, False, c.classify, cache)
        edits = new.get("heightRidgeEdits", [])
        old_rows = {r["id"]: r for r in old["lines"]}
        for edit in edits:
            prior, next_line = edit["before"], edit["after"]
            if prior and (
                prior.get("source") not in model.SOURCES or old_rows.pop(prior["id"]) != prior
            ):
                raise ValueError("Changed a protected or stale line")
            if next_line:
                if next_line["id"] in old_rows:
                    raise ValueError("Duplicate line ID")
                old_rows[next_line["id"]] = next_line
        if (
            old_rows != {r["id"]: r for r in new["lines"]}
            or len(old_rows) != len(new["lines"])
            or new["apexes"] != old["apexes"]
        ):
            raise ValueError("Geometry changes differ from the model decisions")
        extra = close_pairs(new["lines"], c.g) - close_pairs(old["lines"], c.g)
        measures[tier] = {
            k: {
                "v19": a[k][0],
                "v20": b[k][0],
                "lost": sorted(a[k][1] - b[k][1]),
                "gained": sorted(b[k][1] - a[k][1]),
            }
            for k in KINDS
        }
        measures[tier].update(edits=edits, newClosePairs=sorted(extra))
    return measures


def totals(rows):
    out = {}
    for tier in ("automatic", "review"):
        sums = dict(
            changed=sum(bool(r[tier]["edits"]) for r in rows),
            newClosePairs=sum(len(r[tier]["newClosePairs"]) for r in rows),
        )
        for k in KINDS:
            d = {}
            for stage in ("v19", "v20"):
                d[stage] = (
                    {f: sum(r[tier][k][stage][f] for r in rows) for f in rows[0][tier][k][stage]}
                    if rows
                    else {}
                )
            d.update(
                lost=sum(len(r[tier][k]["lost"]) for r in rows),
                gained=sum(len(r[tier][k]["gained"]) for r in rows),
                newDuplicates=sum(
                    max(0, r[tier][k]["v20"]["sameReference"] - r[tier][k]["v19"]["sameReference"])
                    for r in rows
                ),
            )
            sums[k] = d
        out[tier] = sums
    return dict(roofs=len(rows), **out)

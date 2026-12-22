"""Check how much ridge length is supported once per matched line, and inspect close pairs across both flights."""

import numpy as np
from scipy.ndimage import map_coordinates

from .. import roof_line_continuity as geometry
from .. import roof_verified_ridges as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import confirm_verified_ridges as evaluation
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .trace_height_ridges import inputs

AUDIT = evaluation.REPORT / "one-to-one-length.json"


def single_matches(refs, lines, g):
    a = (np.asarray(refs, float) * g).tolist()
    b = [(np.asarray(r["points"]) * g).tolist() for r in lines if r["kind"] == "ridge"]
    pairs = line_match_pairs(a, b)
    return len(pairs), sum(coverage([a[i]], [b[j]])["human"]["matchedM"] for i, j in pairs)


def saddle(c, lines, ids):
    points = [
        np.asarray(next(r["points"] for r in lines if r["id"] == ident)) * c.g for ident in ids
    ]
    left, right, _ = geometry.overlap(*points, 1)
    fraction = np.linspace(0, 1, 11)
    sites = left[:, None] + (right - left)[:, None] * fraction[None, :, None]
    results = {}
    for surface in (c.history, c.judge):
        pos = sites + 0.5 * c.g + surface.offset
        z = map_coordinates(
            surface.dsm,
            np.stack((pos[..., 1], pos[..., 0])),
            order=1,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )
        if np.isfinite(z).all():
            # A shared trough has to be lower than both putative crests.
            drops = np.min(z[:, [0, -1]], axis=1) - np.min(z[:, 1:-1], axis=1)
            results[surface.source] = [round(float(v), 3) for v in drops]
        else:
            results[surface.source] = None
    return results


def run():
    audit = read(evaluation.SCORES)
    if audit["model"] != digest(model.REGISTRATION) or audit["ledger"] != digest(evaluation.LEDGER):
        raise ValueError("Length audit release mismatch")
    rows = saved(evaluation.LEDGER)
    totals = {}
    buildings = {}
    nearby = {}
    for row in rows:
        uid = row["id"]
        im, roof, g, bounds = inputs(uid)
        c = cases.case(uid, row["split"], im, roof, g, bounds)
        before = model.v20.parent.predict(im, roof, g)
        after = model.predict(im, roof, g, c.history)
        refs = c.references()["ridge"]
        group = totals.setdefault(row["split"], {})
        entry = buildings[uid] = {}
        for t in evaluation.first.TIERS:
            entry[t] = {}
            values = group.setdefault(t, dict(v19=0.0, **{"v20.1": 0.0}))
            for version, drawing in (("v19", before), ("v20.1", after)):
                lines = layers(drawing)[t]["lines"]
                matches, metres = single_matches(refs, lines, g)
                if matches != row[t]["ridge"][version]["matched"]:
                    raise ValueError("One-to-one matches changed")
                values[version] += metres
                entry[t][version] = metres
                if version == "v20.1":
                    for a, b, _ in row[t]["newWidePairs"]:
                        nearby.setdefault(uid, {})[a + "/" + b] = saddle(c, lines, (a, b))
    atomic_json(
        AUDIT,
        dict(
            release=audit["model"],
            ledger=audit["ledger"],
            sets=totals,
            perRoof=buildings,
            interveningTroughM=nearby,
        ),
    )


if __name__ == "__main__":
    run()

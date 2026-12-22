"""Pick drawing actions on independent spatial calibration roofs, before opening the test set."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import aerial_valley_roles as previous
from .. import wing_valley_spans as model
from . import calibrate_aerial_valley_roles as calibration
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import WORK, endpoint_gaps
from .valley_span_metrics import measure

DISABLED = dict(add=2.0, pair=2.0, withdraw=0.0)
GRID = dict(
    withdraw=[0, 0.005, 0.012, 0.025, 0.05, 0.08, 0.12, 0.18, 0.24],
    add=[2.0, 0.15, 0.21, 0.27, 0.34, 0.41, 0.48, 0.55, 0.62, 0.70, 0.80],
    pair=[2.0, 0.08, 0.12, 0.17, 0.22, 0.28, 0.34, 0.40, 0.50, 0.60],
)


@cache
def weights():
    if digest(WORK / "trained.npz") != read(WORK / "training.json")["weights"]:
        raise ValueError("Training weights changed")
    with np.load(WORK / "trained.npz", allow_pickle=False) as z:
        return dict(z)


def collect(task):
    raw, row = task
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    card, _ = previous.registered()
    parent = previous.apply(
        raw["graph"], calibration.unpack(raw), g, card["policy"], card["weights"]
    )
    product = model.prepare(parent, roof, g, views, weights())
    outline, p, entries, prior = product if product is not None else (roof, model.EMPTY, [], {})
    return dict(
        id=row["id"],
        g=g,
        views=len(views),
        graph=parent,
        ring=list(outline.exterior.coords),
        holes=[list(h.coords) for h in outline.interiors],
        entries=entries,
        prior=prior,
        numPairs=len(p),
        close=(endpoint_gaps(p, np.array(raw["valley"]).reshape(-1, 2, 2)) <= 0.5).any(0).tolist(),
        valley=raw["valley"],
        shortValley=raw["shortValley"],
        step=raw["step"],
    )


def freeze():
    groups = splits()
    rows = {r["id"]: r for r in groups["calibration"]}
    src = calibration.WORK / "calibration.jsonl.gz"
    if digest(src) != read(calibration.WORK / "calibration-seal.json")["predictions"]:
        raise ValueError("Calibration parent drawings changed")
    with gzip.open(src, "rt") as stream:
        raw = list(map(json.loads, stream))
    inputs = [
        (
            r,
            {
                k: rows[r["id"]][k]
                for k in ("id", "eave", "metresPerPixel", "image", "registeredPhoto")
            },
        )
        for r in raw
    ]
    path = WORK / "calibration.jsonl.gz"
    with ProcessPoolExecutor(6) as pool, gzip.open(path, "wt") as stream:
        for i, r in enumerate(pool.map(collect, inputs, chunksize=2), 1):
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print("Calibration roofs", i, flush=True)

    def has_valley(r):
        return any(q["kind"] == "valley" for q in r["internalLines"])

    prevalence = {
        str(part): sum(has_valley(r) == part for r in groups["calibration"])
        for part in (False, True)
    }
    write(
        WORK / "calibration-seal.json",
        dict(
            weights=digest(WORK / "trained.npz"),
            drawings=digest(path),
            parent=digest(src),
            stratumRoofs=prevalence,
        ),
    )


def assess(job):
    r, policies = job
    g, graph, entries, prior = r["g"], r["graph"], r["entries"], r["prior"]
    outline = Polygon(r["ring"], r["holes"])
    truth = r["valley"]
    original = [q["points"] for q in graph["lines"] if q["kind"] == "valley"]
    base = measure(truth, (np.array(original) * g).tolist())
    base_ids = set(base["matches"])
    metrics = {}
    totals = []
    for p in policies:
        out = model.draw(graph, outline, g, entries, prior, p)
        lines = [q["points"] for q in out["lines"] if q["kind"] == "valley"]
        key = json.dumps(lines)
        if key not in metrics:
            m = measure(truth, (np.array(lines) * g).tolist()) if lines != original else base
            ids = set(m["matches"])
            moves = out.get("wingValleySpans", {}).get("changes", [])
            new = {q["line"] for q in moves if q["action"] != "review"}
            drawn = [q["points"] for q in out["lines"] if q["id"] in new]
            # Credit a newly drawn line only once against a surveyed valley.
            from ..experiments.roof_benchmark.reviews import line_match_pairs

            hits = len(line_match_pairs(truth, (np.asarray(drawn) * g).tolist()))
            unsupported = len(new) - hits
            metrics[key] = [
                len(ids - base_ids),
                len(base_ids - ids),
                (len(lines) - len(ids)) - (len(original) - len(base_ids)),
                m["coveredM"] - base["coveredM"],
                len(m["precise"]) - len(base["precise"]),
                hits,
                unsupported,
                len(m["whole"]) - len(base["whole"]),
            ]
        totals.append(metrics[key])
    return r["id"], np.array(totals)


def select():
    card = read(WORK / "training.json")
    seal = read(WORK / "calibration-seal.json")
    src = WORK / "calibration.jsonl.gz"
    if seal["drawings"] != digest(src) or seal["weights"] != card["weights"]:
        raise ValueError("Calibration inputs differ")
    with gzip.open(src, "rt") as stream:
        rows = list(map(json.loads, stream))
    ration = {
        s: seal["stratumRoofs"][str(s)] / sum(bool(r["valley"]) == s for r in rows)
        for s in (True, False)
    }
    policy, history = {}, {}
    raw_false_budget = 0
    for name, single in (("single", True), ("multiple", False)):
        group = [r for r in rows if (r["views"] == 1) == single]
        weight = np.array([ration[bool(r["valley"])] for r in group])
        current = DISABLED.copy()
        history[name] = []
        with ProcessPoolExecutor(6) as pool:
            for action in ("withdraw", "add", "pair"):
                options = [{**current, action: v} for v in GRID[action]]
                data = np.asarray(
                    [
                        part
                        for _, part in pool.map(assess, [(r, options) for r in group], chunksize=3)
                    ]
                )
                raw = data.sum(0)
                weighted = (data * weight[:, None, None]).sum(0)
                # The calibration set sampled roofs with no valley. Reweight false alarms to the
                # full geographic population before allowing new automatic branches.
                choices = [
                    i
                    for i, (rec, lost, fp, metres, ends, hits, extra, full) in enumerate(weighted)
                    if lost == 0
                    and fp <= 0.001
                    and metres >= -0.001
                    and ends >= 0
                    and full >= 0
                    and raw[i, 2] <= raw_false_budget
                    and raw[i, 3] >= -0.001
                ]
                ix = max(
                    choices,
                    key=lambda k: (
                        # Among policies that hold all three whole-drawing metrics, prioritise
                        # missed branches, then precise ends, then fewer unsupported additions.
                        weighted[k, 0],
                        weighted[k, 4],
                        weighted[k, 7],
                        -weighted[k, 6],
                        -weighted[k, 2],
                        weighted[k, 3],
                        -k,
                    ),
                )
                current = options[ix]
                history[name].append(
                    dict(
                        action=action,
                        choice=current[action],
                        levels=GRID[action],
                        raw=raw.round(4).tolist(),
                        weighted=weighted.round(4).tolist(),
                    )
                )
                print(name, action, current[action], raw[ix].round(2).tolist(), flush=True)
        policy[name] = current
        # Both view counts are strata of the same evaluation population. The entire
        # raw calibration cohort and each prevalence-adjusted stratum must hold precision.
        raw_false_budget -= raw[ix, 2]
    card.update(
        policy=policy,
        calibration=dict(
            **seal,
            roofs=len(rows),
            weightsByPresence=ration,
            metrics=[
                "recovered",
                "lost",
                "netFalse",
                "coveredMChange",
                "bothEndsChange",
                "newTrue",
                "newFalse",
                "wholeChange",
            ],
            closePairs=sum(sum(r["close"]) for r in rows),
            surveyed=sum(len(r["valley"]) for r in rows),
            selection=history,
        ),
    )
    if "field" in seal:
        card["field"] = seal["field"]
        card["fusion"] = seal["fusion"]
        card["fieldTraining"] = read(WORK / "field-training.json")
        card["fieldSources"] = read(WORK / "field-sources.json")
    write(WORK / "selected.json", card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "select"])
    stage = parser.parse_args().stage
    (freeze if stage == "freeze" else select)()

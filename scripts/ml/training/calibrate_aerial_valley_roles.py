"""Select actions on geographic calibration roofs with complete parent drawings."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import aerial_valley_roles as model
from .. import (
    pitched_wing_routing,
    roof_crest_contacts,
    roof_eave_keypoints,
    roof_junction_returns,
    roof_valley_contacts,
)
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_aerial_valley_roles import WORK, short_survey_lines
from .train_intersecting_pitches import WORK as PARENTS
from .train_intersecting_pitches import parent_ids, splits
from .valley_span_metrics import measure

DISABLED = dict(refit=1.01, add=1.01, step=1.01, newStep=1.01, review=0.0)
GRID = dict(
    refit=(0.18, 0.30, 0.45, 0.60),
    step=(0.23, 0.36, 0.48, 0.60, 0.75),
    review=(0.10, 0.18, 0.24, 0.30, 0.36, 0.44),
    add=(0.09, 0.15, 0.24, 0.36, 0.48, 0.60, 0.72),
    newStep=(0.18, 0.26, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85),
)


@cache
def weights():
    with np.load(WORK / "trained.npz", allow_pickle=False) as z:
        return dict(z)


def collect(row):
    cv2.setNumThreads(1)
    roof, g, im, _, views = photographed(row)
    graph = read(PARENTS / "calibration-graphs" / (row["id"] + ".json"))
    graph = roof_valley_contacts.revise(graph, views, roof, g)
    family = graph["roofForm"]["family"]
    graph = model.pitches.revise(graph, family, views, roof, g, row["image"]["sha256"])
    graph = pitched_wing_routing.revise(graph, im, roof, g, views)
    graph = roof_eave_keypoints.fit(graph, roof, g, roof_eave_keypoints.locate(im, roof, g))
    graph = roof_crest_contacts.revise(graph, roof, g, views)
    graph = roof_junction_returns.revise(graph, roof, g, views, image=im)
    result = model.prepare(graph, roof, g, views, weights())
    payload = None
    if result is not None:
        outline, p, s, old, oscores, retained, span, rims, rim_scores, captures = result
        payload = dict(
            ring=list(outline.exterior.coords),
            holes=[list(h.coords) for h in outline.interiors],
            p=p.tolist(),
            s=s.tolist(),
            old=old,
            os=oscores.tolist(),
            keep=retained,
            span=span,
            rims=rims.tolist(),
            rimScores=rim_scores.tolist(),
            captures=captures,
        )
    # Survey geometry is used only to score the already generated paths and decisions.
    short, role = short_survey_lines(row)
    return dict(
        id=row["id"],
        graph=graph,
        g=g,
        prepared=payload,
        valley=[
            (np.asarray(q["points"]) * g).tolist()
            for q in row["internalLines"]
            if q["kind"] == "valley"
        ],
        step=[
            (np.asarray(q["points"]) * g).tolist()
            for q in row["internalLines"]
            if q["kind"] == "terrace-step"
        ]
        + short[role == 1].tolist(),
        shortValley=short[role == 0].tolist(),
    )


def unpack(record):
    a = record["prepared"]
    if a is None:
        return None
    return (
        Polygon(a["ring"], a["holes"]),
        np.asarray(a["p"]).reshape(-1, 2, 2),
        np.asarray(a["s"]).reshape(-1, 3),
        a["old"],
        np.asarray(a["os"]).reshape(-1, 3),
        a["keep"],
        a["span"],
        np.asarray(a["rims"]).reshape(-1, 2, 2),
        np.asarray(a["rimScores"]).reshape(-1, 3),
        a.get("captures"),
    )


def supplied_scores(row):
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    marks = [
        q
        for q in row["internalLines"]
        if q["kind"] in ("valley", "terrace-step") and len(q["points"]) == 2
    ]
    p = np.asarray([q["points"] for q in marks]).reshape(-1, 2, 2) * g
    short, role = short_survey_lines(row)
    paths = np.concatenate((p, short))
    if not len(paths):
        return np.empty((0, 5))
    roles = np.r_[[int(q["kind"] == "terrace-step") for q in marks], role].astype(int)
    s = model.estimates(model.features(model.context(roof, g, views), paths, views, g), weights())
    return np.column_stack((roles, np.arange(len(paths)) >= len(p), s))


def calibrate_roles(card):
    rows = splits()["calibration"]
    with ProcessPoolExecutor(6) as pool:
        scores = np.concatenate(list(pool.map(supplied_scores, rows, chunksize=6)))
    actual = scores[:, 0].astype(int)
    ratios = scores[:, 2] / np.maximum(scores[:, 2] + scores[:, 3], 1e-8)
    # Cap confusion separately in each direction. Equal class weights prevent the large
    # number of surveyed steps from making a blanket step call look reliable.
    low, high = -1, 2
    for cut in np.linspace(0.01, 0.99, 99):
        if cut < 0.5 and np.mean(ratios[actual == 0] <= cut) <= 0.05:
            low = cut
        if cut > 0.5 and np.mean(ratios[actual == 1] >= cut) <= 0.05:
            high = min(cut, high)
    card["policy"]["roleBand"] = [float(low), float(high)]
    card["roleCalibration"] = dict(
        roofs=len(rows),
        valleys=int(sum(actual == 0)),
        steps=int(sum(actual == 1)),
        maximumWrongRoleRate=0.05,
    )


def score_roof(task):
    row, policies = task
    parent, prepared, g = row["graph"], unpack(row), row["g"]
    baseline = [q["points"] for q in parent["lines"] if q["kind"] == "valley"]
    lookup = {}

    def metrics(p):
        key = json.dumps(p)
        if key not in lookup:
            lookup[key] = measure(row["valley"], (np.asarray(p) * g).tolist())
        return lookup[key]

    before = metrics(baseline)
    results = []
    for policy in policies:
        graph = model.apply(parent, prepared, g, policy, "calibration")
        p = [q["points"] for q in graph["lines"] if q["kind"] == "valley"]
        m = metrics(p)
        raised = [
            q["points"]
            for q in graph.get("terraceSteps", [])
            if q.get("source") == "aerial valley role"
        ]
        step_hits = (
            len(measure(row["step"], (np.array(raised) * g).tolist())["matches"]) if raised else 0
        )
        reviewed = [
            q["points"]
            for q in graph.get("visibleSeams", [])
            if q.get("source") == "aerial valley role"
        ]
        known_valleys = row["valley"] + row["shortValley"]
        dropped_true = (
            reference_pairs(np.asarray(raised + reviewed) * g, known_valleys).any(1).sum()
        )
        results.append(
            [
                m["marked"] - len(m["matches"]),
                m["drawn"] - len(m["matches"]),
                m["coveredM"],
                len(m["precise"]),
                len(set(before["matches"]) - set(m["matches"])),
                len(raised),
                step_hits,
                int(dropped_true),
                len(reviewed),
            ]
        )
    return results


def freeze():
    trained = read(WORK / "training.json")
    if trained["weights"] != digest(WORK / "trained.npz"):
        raise ValueError("The development weights changed")
    rows = parent_ids()
    path = WORK / "calibration.jsonl.gz"
    with gzip.open(path, "wt") as f, ProcessPoolExecutor(6) as pool:
        for i, row in enumerate(pool.map(collect, rows, chunksize=2), 1):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print("Calibration roofs", i, flush=True)
    write(
        WORK / "calibration-seal.json",
        dict(weights=trained["weights"], predictions=digest(path), roofs=len(rows)),
    )


def select():
    trained = read(WORK / "training.json")
    seal = read(WORK / "calibration-seal.json")
    path = WORK / "calibration.jsonl.gz"
    if seal["weights"] != trained["weights"] or seal["predictions"] != digest(path):
        raise ValueError("Calibration predictions and trained weights must match")
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    selected = DISABLED.copy()
    history = []
    baseline = None
    with ProcessPoolExecutor(6) as pool:
        for action, cutoffs in GRID.items():
            policies = [selected] + [{**selected, action: cut} for cut in cutoffs]
            outcome = np.sum(
                list(pool.map(score_roof, [(r, policies) for r in rows], chunksize=4)), axis=0
            )
            if baseline is None:
                baseline = outcome[0]
            # Recover missed or imprecise endpoints without trading away earlier matches.
            # A new automatic raised-step label must earn at least two correct calls
            # for every wrong one on the unfiltered parent predictions.
            valid = [
                i
                for i, (miss, fp, length, precise, lost, steps, correct, dropped, _) in enumerate(
                    outcome
                )
                if miss <= baseline[0]
                and fp <= baseline[1]
                and length >= baseline[2] - 0.001
                and precise >= baseline[3]
                and lost == 0
                and dropped == 0
                and (not steps or correct >= 2 and correct >= 2 * (steps - correct))
            ]
            winner = min(
                valid,
                key=lambda i: (
                    outcome[i, 0],
                    -outcome[i, 3],
                    -outcome[i, 6],
                    outcome[i, 1],
                    -outcome[i, 2],
                    i,
                ),
            )
            selected = policies[winner]
            history.append(
                dict(
                    action=action,
                    policies=policies,
                    outcomes=outcome.round(4).tolist(),
                    selected=winner,
                )
            )
            print(action, selected[action], outcome[winner].round(2).tolist(), flush=True)
    trained.update(
        policy=selected,
        calibration=dict(
            **seal,
            columns=[
                "misses",
                "false",
                "coveredM",
                "bothEnds",
                "lost",
                "stepCalls",
                "stepMatches",
                "knownValleysWithheld",
                "review",
            ],
            selection=history,
        ),
    )
    calibrate_roles(trained)
    write(WORK / "selected.json", trained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "select"))
    {"freeze": freeze, "select": select}[parser.parse_args().stage]()

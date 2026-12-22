"""Replay and seal the aerial drawing, then judge it against the frozen straight-handle baseline."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

from .. import aerial_valley_roles as model
from .. import roof_crest_contacts, roof_junction_returns
from . import check_pitched_wing_corners as eaves
from . import check_straight_return_handles as baseline
from . import check_wing_crest_contacts as judge
from .calibrate_aerial_valley_roles import supplied_scores
from .small_eave_returns import digest, read, write
from .train_aerial_valley_roles import WORK
from .valley_span_metrics import measure

OUT = Path("docs/mooroolbark-residential/aerial-valley-roles")


@cache
def trained():
    card = read(WORK / "selected.json")
    path = WORK / "trained.npz"
    if digest(path) != card["weights"]:
        raise ValueError("Weights changed after calibration")
    with np.load(path, allow_pickle=False) as z:
        return card, dict(z)


def photographic_input(task):
    row = task[0]  # Holds only image, scale and eave data, never reference lines or survey heights.
    roof, g, views, parent = eaves.replay(task)
    parent = roof_crest_contacts.revise(parent, roof, g, views)
    with Image.open(row["image"]["path"]) as image:
        parent = roof_junction_returns.revise(parent, roof, g, views, image=image)
    return g, views, parent, model.prepare(parent, roof, g, views, trained()[1])


def prediction(task):
    row = task[0]
    g, views, parent, prepared = photographic_input(task)
    card, _ = trained()
    current = model.apply(parent, prepared, g, card["policy"], card["weights"])
    changes = current.get("aerialValleyRoles", {})
    known = {q["line"]: q["after"] for q in parent.get("junctionReturns", {}).get("lines", [])}
    final = {q["id"]: q for q in current["lines"]}
    if any(
        key not in final or final[key]["points"] != points or final[key]["kind"] != "valley"
        for key, points in known.items()
    ):
        raise ValueError("A previously resolved straight connector changed")
    old = {q["id"]: q["points"] for q in parent["lines"]}
    by_id = {
        q["id"]: q["points"]
        for q in [
            *current["lines"],
            *current.get("visibleSeams", []),
            *current.get("terraceSteps", []),
        ]
    }
    return dict(
        id=row["id"],
        before=eaves.valleys(parent),
        after=eaves.valleys(current),
        changes=[
            {**q, "before": old.get(q["line"]), "after": by_id[q["line"]]}
            for q in changes.get("changes", [])
        ],
        confirmedGeometry=known,
        checkedRoles=changes.get("protectedJunctions", []),
        suggestions=changes.get("suggestions", []),
        captures=len(views),
        otherFolds={
            kind: {
                k: [q["points"] for q in graph["lines"] if q["kind"] == kind]
                for k, graph in (("before", parent), ("after", current))
            }
            for kind in ("ridge", "hip")
        },
    )


def freeze():
    prior = baseline.WORK / "predictions.jsonl"
    reference = read(baseline.OUT / "comparison.json")["seal"]
    if (
        digest(prior) != reference["predictions"]
        or digest(Path(roof_junction_returns.__file__)) != reference["inference"]
        or digest(roof_junction_returns.PROFILE) != reference["opticalProfile"]
    ):
        raise ValueError("The straight-handle comparison has changed")
    model_file = Path(model.__file__)
    stamp = dict(
        inference=digest(model_file),
        weights=digest(WORK / "trained.npz"),
        policy=digest(WORK / "selected.json"),
        parent=digest(prior),
    )
    with prior.open() as f:
        old = {r["id"]: r for r in map(json.loads, f)}
    with ProcessPoolExecutor(6) as pool:
        result = list(pool.map(prediction, eaves.replay_inputs(), chunksize=3))
    if len(result) != len(old) or {r["id"] for r in result} != old.keys():
        raise ValueError("Roof roster differs")
    for row in result:
        earlier = old[row["id"]]
        if row["before"] != earlier["after"] or any(
            arms["before"] != earlier["otherFolds"][k]["after"]
            for k, arms in row["otherFolds"].items()
        ):
            raise ValueError("Parent folds differ on " + row["id"])
    if (
        stamp["inference"] != digest(model_file)
        or stamp["policy"] != digest(WORK / "selected.json")
        or stamp["weights"] != digest(WORK / "trained.npz")
    ):
        raise ValueError("Model changed during inference")
    output = WORK / "predictions.jsonl"
    output.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in result))
    write(WORK / "seal.json", dict(**stamp, predictions=digest(output)))


def classify_marks(row):
    """Role-only diagnostic with the endpoints supplied. It never feeds the drawing or its score."""
    counts = Counter()
    band = trained()[0]["policy"]["roleBand"]
    for role, short, *scores in supplied_scores(row):
        gold = "terrace-step" if role else "valley"
        kind = model.crease_role(scores, band)
        bucket = "short" if short else "catalogue"
        counts["/".join((bucket, gold, kind))] += 1
    return counts


def candidate_junctions(task):
    g, _, _, prepared = photographic_input(task)
    if prepared is None:
        return task[0]["id"], [], []
    paths, scores = prepared[1:3]
    cut = trained()[0]["policy"]["add"]
    plausible = (model.rank(scores) >= cut) & (scores[:, 0] > scores[:, 1])
    return task[0]["id"], paths * g, plausible


def check_missed_junctions(misses):
    """Compare sealed misses with junction candidates independently generated from each aerial."""
    groups, details = {}, {}
    tasks = [task for task in eaves.replay_inputs() if task[0]["id"] in misses]
    with ProcessPoolExecutor(6) as pool:
        for uid, paths, plausible in pool.map(candidate_junctions, tasks, chunksize=3):
            group, marked = misses[uid]
            counts = groups.setdefault(group, Counter())
            by_mark = []
            for index, reference in marked:
                state = "noProposals"
                if len(paths):
                    ends = np.asarray(reference)[[0, -1]]
                    gap = np.minimum(
                        np.linalg.norm(paths - ends, axis=2).max(1),
                        np.linalg.norm(paths - ends[::-1], axis=2).max(1),
                    )
                    exact = gap <= 0.5
                    state = "noPairWithinTolerance"
                    if exact.any():
                        state = "passedRoleAndRank" if plausible[exact].any() else "belowRoleOrRank"
                counts[state] += 1
                by_mark.append(dict(valleyIndex=index, result=state))
            details[uid] = by_mark
    if set(misses) != set(details):
        raise ValueError("Missing roof in junction audit")
    write(OUT / "missed-junctions.json", dict(toleranceM=0.5, groups=groups, roofs=details))


def report():
    judge.score(WORK, OUT, Path(model.__file__), baseline.OUT)
    population = eaves.parent.population()
    frozen = {
        r["id"]: r for r in map(json.loads, (WORK / "predictions.jsonl").read_text().splitlines())
    }
    detail, groups, stepped, misses = {}, {}, [], {}
    for row in population:
        r = frozen[row["id"]]
        survey = row["split"] != "human-evaluation"
        group = (
            ("stepped survey test" if eaves.parent.stepped(row) else "unstepped survey control")
            if survey
            else "Mooroolbark other human edits"
        )
        g = row["metresPerPixel"]
        refs = [
            (np.asarray(q["points"]) * g).tolist()
            for q in row["internalLines"]
            if q["kind"] == "valley"
        ]
        steps = [
            (np.asarray(q["points"]) * g).tolist()
            for q in row["internalLines"]
            if q["kind"] == "terrace-step"
        ]
        arms, matches = {}, {}
        for arm in ("before", "after"):
            paths = (np.asarray(r[arm]) * g).tolist()
            m = measure(refs, paths)
            arms[arm] = dict(
                bothEnds=len(m["precise"]),
                missed=len(refs) - len(m["matches"]),
                coveredM=round(m["coveredM"], 4),
                drawn=m["drawn"],
                matchedSteps=len(measure(steps, paths)["matches"]) if survey else None,
            )
            matches[arm] = set(m["matches"])
        missing = [(i, ref) for i, ref in enumerate(refs) if i not in matches["after"]]
        if missing:
            misses[row["id"]] = group, missing
        if group == "stepped survey test":
            stepped.append(row)
        added = len(matches["after"] - matches["before"])
        lost = len(matches["before"] - matches["after"])
        sums = groups.setdefault(group, Counter())
        sums.update(q["action"] for q in r["changes"])
        sums.update(q["action"] for q in r["suggestions"])
        sums.update(["singleAerialRoofs" if r["captures"] == 1 else "multipleAerialRoofs"])
        sums.update(
            dict(
                recovered=added,
                lost=lost,
                bothEndsBefore=arms["before"]["bothEnds"],
                bothEndsAfter=arms["after"]["bothEnds"],
            )
        )
        if survey:
            sums.update(
                stepConfusionsBefore=arms["before"]["matchedSteps"],
                stepConfusionsAfter=arms["after"]["matchedSteps"],
            )
        if r["changes"] or not survey:
            detail[r["id"]] = dict(
                group=group,
                scene=row.get("scene"),
                **arms,
                recovered=added,
                lost=lost,
                changes=r["changes"],
                suggestions=r["suggestions"],
                protected=r["confirmedGeometry"],
                protectedRoles=r["checkedRoles"],
            )
    with ProcessPoolExecutor(6) as pool:
        role = sum((Counter(q) for q in pool.map(classify_marks, stepped, chunksize=3)), Counter())
    write(
        OUT / "junctions-and-roles.json", dict(groups=groups, suppliedEndpoints=role, roofs=detail)
    )
    check_missed_junctions(misses)
    print(json.dumps(dict(groups=groups, suppliedEndpoints=role), indent=2), flush=True)


if __name__ == "__main__":
    freeze()
    report()

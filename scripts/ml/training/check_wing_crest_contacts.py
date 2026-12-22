"""Replay the frozen eave-corner release and score a joint crest fit on the same original photos."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import roof_crest_contacts
from . import check_pitched_wing_corners as previous
from . import check_valley_contacts as judge
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure

WORK = Path(".run/wing-crest-refit")
OUT = Path("docs/mooroolbark-residential/wing-crest-contacts")


def prediction(task):
    row, _, _, _ = task
    roof, g, views, old = previous.replay(task)
    new = roof_crest_contacts.revise(old, roof, g, views)
    return {
        "id": row["id"],
        "before": previous.valleys(old),
        "after": previous.valleys(new),
        "otherFolds": {
            kind: {
                arm: [q["points"] for q in drawing["lines"] if q["kind"] == kind]
                for arm, drawing in (("before", old), ("after", new))
            }
            for kind in ("ridge", "hip")
        },
        "changes": new.get("crestContacts", {}).get("ridges", []),
    }


def run():
    source = read(previous.OUT / "comparison.json")
    prior_file = previous.WORK / "sealed.jsonl"
    if (
        source["seal"]["inference"] != previous.dependencies()
        or digest(prior_file) != source["seal"]["predictions"]
    ):
        raise ValueError("The baseline has changed")
    previous_lines = {q["id"]: q["after"] for q in map(json.loads, prior_file.open())}
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(prediction, previous.replay_inputs(), chunksize=4))
    if {r["id"]: r["before"] for r in results} != previous_lines:
        raise ValueError("Previous valley drawings differ from the frozen baseline")
    frozen = WORK / "predictions.jsonl"
    WORK.mkdir(parents=True, exist_ok=True)
    frozen.write_text("".join(json.dumps(q, separators=(",", ":")) + "\n" for q in results))
    seal = dict(
        predictions=digest(frozen),
        parent=digest(prior_file),
        inference=digest(Path(roof_crest_contacts.__file__)),
    )
    write(WORK / "seal.json", seal)
    score()


def score(
    work=WORK, out=OUT, inference=Path(roof_crest_contacts.__file__), baseline_out=previous.OUT
):
    path = work / "predictions.jsonl"
    seal = read(work / "seal.json")
    if digest(path) != seal["predictions"] or seal["inference"] != digest(inference):
        raise ValueError("Frozen predictions differ")
    predictions = {r["id"]: r for r in map(json.loads, path.open())}
    baseline = read(baseline_out / "comparison.json")
    groups, folds, changes = {}, {}, []
    for row in previous.parent.population():
        p = predictions[row["id"]]
        g = row["metresPerPixel"]
        human = row["split"] == "human-evaluation"
        group = (
            "Mooroolbark other human edits"
            if human
            else (
                "stepped survey test"
                if previous.parent.stepped(row)
                else "unstepped survey control"
            )
        )
        s = groups.setdefault(group, dict(roofs=0, changed=0, before=Counter(), after=Counter()))
        s["roofs"] += 1
        s["changed"] += bool(p["changes"])
        truth = [np.asarray(q["points"]) * g for q in row["internalLines"] if q["kind"] == "valley"]
        case = {"id": row["id"], "group": group, "changes": p["changes"]}
        for arm in ("before", "after"):
            predicted = [np.asarray(q) * g for q in p[arm]]
            details = measure(truth, predicted)
            metrics = judge.metrics(truth, p[arm], g, not human or row["foldsComplete"])
            metrics["whole"] = len(details["whole"])
            s[arm].update(metrics)
            case[arm] = {**metrics, "unsupportedM": details["unsupportedM"]}
        counts = folds.setdefault(group, {})
        case["otherFolds"] = {}
        for kind, arms in p["otherFolds"].items():
            references = [
                np.asarray(q["points"]) * g for q in row["internalLines"] if q["kind"] == kind
            ]
            counter = counts.setdefault(kind, {"before": Counter(), "after": Counter()})
            totals = {}
            for arm in ("before", "after"):
                totals[arm] = (
                    totals["before"]
                    if arm == "after" and arms["after"] == arms["before"]
                    else judge.metrics(references, arms[arm], g, not human or row["foldsComplete"])
                )
                counter[arm].update(totals[arm])
            case["otherFolds"][kind] = totals
        if p["changes"]:
            changes.append(case)
    for k, s in groups.items():
        for arm in ("before", "after"):
            s[arm] = {name: round(v, 3) for name, v in s[arm].items()}
        if s["before"] != baseline["groups"][k]["after"]:
            raise ValueError("Previous aggregate differs on " + k)
    for group, by_kind in folds.items():
        for kind, arms in by_kind.items():
            for arm, values in arms.items():
                arms[arm] = {name: round(v, 3) for name, v in values.items()}
            if (
                "otherFolds" in baseline
                and arms["before"] != baseline["otherFolds"][group][kind]["after"]
            ):
                raise ValueError(f"Previous {kind} aggregate differs on {group}")
    write(
        out / "comparison.json",
        dict(seal=seal, groups=groups, otherFolds=folds, changedRoofs=changes),
    )
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    run()

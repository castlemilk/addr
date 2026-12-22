"""Score the straight-through handle selection against frozen opposite-rim drawings."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from .. import roof_junction_returns
from . import check_roof_junction_returns as prior
from .small_eave_returns import digest, read, write

WORK = Path(".run/straight-return-handles")
OUT = Path("docs/mooroolbark-residential/straight-return-handles")


def run():
    baseline = prior.WORK / "predictions.jsonl"
    pinned = read(prior.OUT / "comparison.json")["seal"]
    if (
        digest(baseline) != pinned["predictions"]
        or digest(roof_junction_returns.PROFILE) != pinned["opticalProfile"]
        or digest(Path(prior.roof_crest_contacts.__file__))
        != read(prior.previous.OUT / "comparison.json")["seal"]["inference"]
    ):
        raise ValueError("A frozen drawing, parent model or optical weight has changed")
    with baseline.open() as f:
        old = {r["id"]: r for r in map(json.loads, f)}
    model = Path(roof_junction_returns.__file__)
    sha = digest(model)
    with ProcessPoolExecutor(6) as pool:
        predict = partial(prior.prediction, version=roof_junction_returns.VERSION)
        new = list(pool.map(predict, prior.eaves.replay_inputs(), chunksize=4))
    if len(new) != len(old) or {r["id"] for r in new} != old.keys() or digest(model) != sha:
        raise ValueError("Population or inference changed during the replay")
    for row in new:
        previous = old[row["id"]]
        if row["before"] != previous["before"]:
            raise ValueError("Incoming valley geometry changed on " + row["id"])
        row["before"] = previous["after"]
        changed = row["before"] != row["after"]
        for kind, arms in row["otherFolds"].items():
            baseline_arms = previous["otherFolds"][kind]
            if arms["before"] != baseline_arms["before"]:
                raise ValueError(f"Incoming {kind} geometry changed on {row['id']}")
            arms["before"] = baseline_arms["after"]
            changed |= arms["before"] != arms["after"]
        row["changes"] = (
            {"previous": previous["changes"], "current": row["changes"]} if changed else []
        )
    WORK.mkdir(parents=True, exist_ok=True)
    artifact = WORK / "predictions.jsonl"
    artifact.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in new))
    write(
        WORK / "seal.json",
        {
            "inference": sha,
            "predictions": digest(artifact),
            "parent": digest(baseline),
            "opticalProfile": pinned["opticalProfile"],
        },
    )
    prior.previous.score(WORK, OUT, model, prior.OUT)


if __name__ == "__main__":
    run()

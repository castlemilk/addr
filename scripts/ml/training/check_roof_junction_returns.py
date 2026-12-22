"""Compare photographed upper returns with the frozen wing-crest release on identical roofs."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from .. import roof_crest_contacts, roof_junction_returns
from . import check_pitched_wing_corners as eaves
from . import check_wing_crest_contacts as previous
from .small_eave_returns import digest, read, write

WORK = Path(".run/upper-valley-returns")
OUT = Path("docs/mooroolbark-residential/upper-valley-returns")


def prediction(task, *, version=roof_junction_returns.OPPOSITE_RIMS):
    row, _, _, _ = task
    roof, g, views, drawing = eaves.replay(task)
    old = roof_crest_contacts.revise(drawing, roof, g, views)
    with Image.open(row["image"]["path"]) as photo:
        new = roof_junction_returns.revise(old, roof, g, views, image=photo, version=version)
    return dict(
        id=row["id"],
        before=eaves.valleys(old),
        after=eaves.valleys(new),
        otherFolds={
            kind: {
                arm: [q["points"] for q in draw["lines"] if q["kind"] == kind]
                for arm, draw in (("before", old), ("after", new))
            }
            for kind in ("ridge", "hip")
        },
        changes=new.get("junctionReturns", {}).get("lines", []),
    )


def run():
    baseline = previous.WORK / "predictions.jsonl"
    seal = read(previous.OUT / "comparison.json")["seal"]
    if (
        digest(baseline) != seal["predictions"]
        or digest(Path(roof_crest_contacts.__file__)) != seal["inference"]
        or digest(eaves.WORK / "sealed.jsonl") != seal["parent"]
        or eaves.dependencies() != read(eaves.OUT / "comparison.json")["seal"]["inference"]
    ):
        raise ValueError("Frozen baseline has changed")
    with baseline.open() as f:
        prior = {q["id"]: q for q in map(json.loads, f)}
    model_file = Path(roof_junction_returns.__file__)
    model_sha, profile_sha = digest(model_file), digest(roof_junction_returns.PROFILE)
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(prediction, eaves.replay_inputs(), chunksize=4))
    if model_sha != digest(model_file) or profile_sha != digest(roof_junction_returns.PROFILE):
        raise ValueError("The junction model changed during prediction")
    if {q["id"] for q in results} != set(prior) or len(results) != len(prior):
        raise ValueError("Roof population differs")
    for q in results:
        old = prior[q["id"]]
        if q["before"] != old["after"] or any(
            arms["before"] != old["otherFolds"][kind]["after"]
            for kind, arms in q["otherFolds"].items()
        ):
            raise ValueError("Previous folds differ on " + q["id"])
    WORK.mkdir(exist_ok=True, parents=True)
    output = WORK / "predictions.jsonl"
    output.write_text("".join(json.dumps(q, separators=(",", ":")) + "\n" for q in results))
    write(
        WORK / "seal.json",
        dict(
            predictions=digest(output),
            parent=digest(baseline),
            inference=model_sha,
            opticalProfile=profile_sha,
        ),
    )
    previous.score(WORK, OUT, model_file, previous.OUT)


if __name__ == "__main__":
    run()

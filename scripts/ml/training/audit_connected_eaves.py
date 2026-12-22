"""Reproduce final inference in a clean process, check the frozen evidence and regenerate the scores."""

import json
from pathlib import Path

from . import diagnose_connected_eaves as position
from . import final_connected_eaves as final
from . import gallery_connected_eaves as view
from . import predict_connected_eaves as live
from . import refit_connected_eaves as train
from .reserve_connected_eaves import BASE, OUT, SPLIT, WORK, check, digest, read, save

DECISION = OUT / "decision.json"


def exact(value, path):
    if json.loads(json.dumps(value)) != read(path):
        raise ValueError(str(path))


def validate():
    check()
    candidate = final.run
    previous = candidate.previous
    first = live.first
    files = [
        SPLIT,
        Path(__file__),
        Path(live.__file__),
        Path(view.__file__),
        view.TEMPLATE,
        view.HTML,
        view.previous.REVIEWS,
        Path(position.__file__),
        position.REPORT,
        Path(__file__).parents[1] / "tests/test_connected_eaves.py",
        *(OUT / f"{n}.png" for n in (236, 250, 231, 243, 224)),
    ]
    for stage in [
        first,
        candidate.run.prior,
        candidate.run,
        candidate.stress,
        previous,
        candidate,
    ]:
        exact(stage.signature(), stage.LOCK)
        files.append(stage.LOCK)
    earlier = final.full.earlier
    for doc in [
        live.inputs.trainer.FIT,
        first.select.FIT,
        train.FIT,
        candidate.run.prior.angle.FIT,
        previous.fit.REPORT,
        final.score.REPORT,
        earlier.second.REPORT,
        earlier.REPORT,
        final.full.REPORT,
        final.REPORT,
    ]:
        for name, h in read(doc)["files"].items():
            if digest(Path(name)) != h:
                raise ValueError(name)
        files.append(doc)
    for group in ["train", "calibration", *first.GROUPS]:
        a = read(live.inputs.META)[group]
        b = read(first.select.prep.META)[group]
        if a["source"] != live.inputs.signature() or b["source"] != first.select.prep.signature():
            raise ValueError("Source")
        if a["sha"] != digest(WORK / (group + ".joblib")) or b["sha"] != digest(
            WORK / ("material-" + group + ".joblib")
        ):
            raise ValueError("Cache")
    if read(train.extra.EXTRA)["source"] != train.extra.signature():
        raise ValueError("Training inputs")
    for group in read(train.extra.EXTRA)["groups"].values():
        if digest(Path(group["file"])) != group["sha"]:
            raise ValueError("Extended masks")
    print("Signatures verified")
    actual = live.replay()
    print(actual)
    # Re-score every case, including every unchanged case, from frozen polygon coordinates.
    scored = read(final.DETAIL)
    history = {a["code"]: (k, a) for k in ("edited", "accepted") for a in scored[k]}
    seen = {k: 0 for k in scored}
    records = candidate.merge()
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        for name, item in pool.map(
            final.score.evaluate, final.score.jobs(records, history), chunksize=48
        ):
            j = seen[name]
            prior = scored[name][j]
            if (
                item["code"] != prior["code"]
                or item["values"] != prior["values"]
                or item["lost"] != prior["lost"]
            ):
                raise ValueError(("Wrong grade", name, j))
            seen[name] += 1
    if seen != {k: len(v) for k, v in scored.items()}:
        raise ValueError("Mismatch")
    print("Scored", seen)
    exact(candidate.stress.evaluate(), candidate.stress.REPORT)
    exact(final.report(scored), final.REPORT)
    exact(position.report(), position.REPORT)
    if view.build() != view.HTML.read_text():
        raise ValueError("Gallery changed")
    print("Stress, scores and gallery verified")
    return dict(
        parent=BASE,
        replay=actual,
        counts=seen,
        decision="Hold for independent local confirmation. Preserve all live outlines and weights.",
        files={str(f): digest(f) for f in files},
    )


if __name__ == "__main__":
    decision = validate()
    if DECISION.exists():
        exact(decision, DECISION)
    else:
        save(DECISION, decision)
    print(digest(DECISION))

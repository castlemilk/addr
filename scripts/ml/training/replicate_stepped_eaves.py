"""Independent confirmation of a stricter trial. Compare the two possible stopping lines."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import countercheck_stepped_eaves as test
from . import freeze_stepped_eaves as run
from .train_stepped_eaves import OUT, bank, digest, losses, read, save

OUTPUT = OUT / "second.json"
LOCK = OUT / "second-locked.json"


def rules(reason, checks, rect, pad, dims):
    if reason == "wing":
        old, new, body, _ = checks
        return "wing" if old < 0.2 and new > 0.8 and body > 0.2 else "uncertain edge"
    if (
        reason == "turn"
        and pad > 0
        and ((rect < pad).any() or (rect >= np.asarray(dims) - pad).any())
    ):
        # Keep the lower bound separate from a final eave. Input truncation
        # is observable without looking at the evaluation geometry.
        return "partial extension"
    return "unverified scope"


def second(inputs):
    code, p, rgb, g, near, protect, pad, image = inputs
    first, rects = run.predict(*inputs)
    winner = first["selected"]
    state = "held"
    check = None
    if winner:
        rect = np.asarray(winner["patch"]) + pad
        check = test.compare(p, rgb, g, [rect], run.heads)[0].tolist()
        state = rules(first["reason"], check, rect, pad, rgb.shape[1::-1])
    return dict(
        code=code,
        image=image,
        n=len(rects),
        first=first["reason"],
        checks=check,
        decision=state,
        proposal=first["actions"].get("trial"),
        accepted=state in ("wing", "partial extension"),
    )


def external(job):
    site, index, row = job
    p, _, rgb, g, seed = bank.survey(row)
    image = row["input"]["image"]["sha256"]
    results = []
    for name, q in [("clean", p)] + [(k, u) for k, u in losses(p, g, seed) if k == "wing"]:
        uid = f"{site}-{index}-{name}"
        r = second((uid, q, rgb, g, [], False, 0, image))
        r.update(index=index, kind=name, site=site, before=list(q.exterior.coords), g=g)
        results.append(r)
    return results


def signature():
    if run.signature() != read(run.LOCK):
        raise ValueError("Broken parent")
    files = [
        run.LOCK,
        Path(__file__),
        Path(test.__file__),
        Path(__file__).with_name("judge_stepped_eaves.py"),
        OUTPUT,
        OUT / "countercheck.json",
        OUT / "replication-plan.md",
        OUT / "replication.json",
    ]
    return {p.name: digest(p) for p in files}


def main():
    run.init()
    test.reserve()
    previous = {a["code"]: a for arr in read(run.PRED).values() for a in arr}
    all_rows = [second(data) for data in run.local_inputs()]

    def tasks():
        reserved = set(read(OUT / "replication.json")["eligible"])
        for k in [*run.TEST, "repeat"]:
            for i, (_, row) in enumerate(bank.roster(k)):
                if k != "repeat" or i in reserved:
                    yield k, i, row

    with ProcessPoolExecutor(5, initializer=run.init) as pool:
        for rows in pool.map(external, tasks(), chunksize=6):
            all_rows.extend(rows)
    known = {a["code"] for a in all_rows if a.get("site") != "repeat"}
    if set(previous) != known or len(all_rows) != len({a["code"] for a in all_rows}):
        raise ValueError("Paired roster changed")
    for row in all_rows:
        code = row["code"]
        if code in previous and (
            row["image"] != previous[code]["image"]
            or row["proposal"] != previous[code]["actions"].get("trial")
        ):
            raise ValueError("First stage changed")
    save(OUTPUT, all_rows)
    save(LOCK, signature())
    print("Locked", len(all_rows), digest(LOCK))


if __name__ == "__main__":
    main()

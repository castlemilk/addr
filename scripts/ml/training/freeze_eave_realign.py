"""Seal all model proposals including the raw moves, upper level and no-change cases."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from shapely import affinity

from .. import roof_eave_actions as actions
from . import rank_eave_realign as trainer
from .freeze_visible_eaves import neighbours
from .reserve_eave_realign import OUT, WORK, check, digest, read, save, source

PRED = WORK / "frozen.json"
LOCK = OUT / "lock.json"


def main_choice(row, z, cutoffs, others):
    p = row["p"]
    g = row["g"]
    choices = z["options"]
    scores = np.maximum(z["side"], z["rigid"])
    raw, j = actions.choose(row, choices, scores, cutoffs, others)
    selected = p
    status = "unchanged"
    # A single-image shift cannot establish which capture moved. Audit it separately.
    if j is not None:
        v = choices[j]
        if v.kind == "rigid":
            status = "check camera"
        elif v.quality < 0.10 or z["upper"][j] >= cutoffs["upper"]:
            status = "competing surface"
        elif v.width > 0.35 and v.quality >= 0.10:
            status = "repair"
            selected = raw
    iu = None
    upper = p
    if len(choices):
        idx = int(np.argmax(z["upper"]))
        if z["upper"][idx] >= cutoffs["upper"]:
            upper, iu = choices[idx].q, idx
    rigid = affinity.translate(p, *(z["shift"] / g))
    simple = p
    sides = [s for s in choices if s.kind == "side"]
    if sides:
        candidate = max(sides, key=lambda a: a.quality)
        if candidate.quality > 0.20:
            simple = candidate.q
    result = dict(
        before=p, translation=rigid, simple=simple, learned=raw, protected=selected, upper=upper
    )
    if row["kind"] == "upper":
        # Benchmark this output only for the explicitly requested upper extent.
        result = dict(before=p, simple=simple, upper=upper)
    alternatives = [
        dict(
            kind=a.kind,
            span=a.edge,
            width=a.width,
            angle=a.slope,
            score=float(scores[k]),
            level=float(z["upper"][k]),
            gain=a.quality,
            poly=source.dump(a.q),
        )
        for k, a in enumerate(choices)
    ]
    return dict(
        code=row["code"],
        g=g,
        kind=row["kind"],
        image=row["photo"],
        shift=z["shift"].tolist(),
        status=status,
        choice=j,
        levelChoice=iu,
        proposals=alternatives,
        shapes={k: source.dump(q) for k, q in result.items()},
    )


def assignments(group, pool):
    raw = joblib.load(WORK / (group + ".joblib"))
    if group == "local":
        local = list(source.local_inputs())
        for batch, r in zip(raw, local, strict=True):
            if batch["code"] != r["code"]:
                raise ValueError("Wrong replay")
        index = {r["code"]: list(neighbours(r, local)) for r in local}
        sets = [[row] for row in raw]
    else:
        index = {}
        sets = raw
    batch = [r for pair in sets for r in pair]
    options = [o for case in pool.map(trainer.options, sets, chunksize=8) for o in case]
    return batch, options, index


def signature():
    return {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(actions.__file__),
            trainer.LOCK,
            trainer.samples.SEAL,
            PRED,
        ]
    }


def main():
    check()
    models, cutoffs = trainer.load()
    samples = read(trainer.samples.SEAL)
    if PRED.exists() or LOCK.exists():
        raise ValueError("Frozen outputs")
    for a in samples["groups"].values():
        if digest(Path(a["file"])) != a["sha"]:
            raise ValueError("Input drift")
    output = {}
    with ProcessPoolExecutor(4) as pool:
        for group in ["local", "confirmation", "unseen"]:
            batch, options, index = assignments(group, pool)
            trainer.predict(options, models)
            output[group] = [
                main_choice(r, z, cutoffs, index.get(r["code"], []))
                for r, z in zip(batch, options, strict=True)
            ]
            print(group, len(batch))
    save(PRED, output)
    save(LOCK, signature())
    print("sealed", digest(LOCK))


if __name__ == "__main__":
    main()

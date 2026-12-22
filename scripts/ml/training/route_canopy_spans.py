"""Learn obscured contour geometry without learning the colour of synthetic dropout.

The tree mask determines where to look. Geometry determines how much to close.
"""

import pickle
from collections import Counter

from . import rough_canopy_spans as rough
from . import train_canopy_spans as train
from .reserve_canopy_spans import OUT, ROOT, confirm, files, read, seal, verify

PARAM = ROOT / "canopy.pkl"
RULE = OUT / "route.json"


def reason(o):
    if o["veto"]:
        return o["veto"]
    a = o["appearance"]
    if a["tree"] < 0.5 or max(a["old_occluded"], a["new_occluded"]) < 0.5:
        return "insufficient obstruction"
    if a["old_edge"] > 0.5 and a["old_occluded"] < 0.5 and a["new_edge"] < a["old_edge"]:
        return "exposed eave"
    return ""


def condition(o):
    d = o["geometry"].copy()
    # Normalise by the size of the repair, avoiding dependence on the simulated bite radius.
    length = d["longest"] + (d["shortest"] if d["legs"] == 2 else 0)
    d.update(
        elongation=d["area"] / (d["depth"] * d["chord"]),
        rightEnds=min(abs(d["turnA"]), abs(d["turnB"])),
        vertexDensity=d["links"] / d["chord"],
        rectified=d["oldAxis"] - d["axisError"],
        consistency=d["runGap"] / length,
        weaker=min(d["turnA"], d["turnB"]),
        stronger=max(d["turnA"], d["turnB"]),
        spread=d["shortest"] / d["longest"],
        fraction=d["eaves"] / length,
        two=d["supported"] / length,
    )
    return dict(o, geometry=d)


def packet(row, masked=True):
    return dict(
        row,
        options=[
            dict(condition(o), veto=reason(o) if masked else o["veto"]) for o in row["options"]
        ],
    )


def main():
    verify()
    confirm(read(rough.LOCK)["files"])
    confirm(read(train.record("fit"))["files"])
    data = read(train.bank("fit")) + read(rough.CACHE)
    # Classify all true recesses as hard negatives. The shape model never sees RGB,
    # vegetation confidence, the example ID, split, or simulated mask metadata.
    fit = [
        packet(r, False) for r in data if r["role"] == "train" and not r["mode"].startswith("clear")
    ]
    val = [packet(r) for r in data if r["role"] == "calibration"]
    assert len({r["key"] for r in fit}) == 73 and len({r["key"] for r in val}) == 11
    if {r["key"] for r in fit} & {r["key"] for r in val}:
        raise ValueError("Shared roof")
    model = train.fit(fit, False)
    orders = train.rank(model, val)
    result = train.sweep(val, orders, False)
    additions = Counter()
    for r, order in zip(val, orders, strict=True):
        j, _ = train.decide(r, order, result["chosen"]["threshold"], False)
        if j is not None:
            additions[r["mode"]] += 1
    data = pickle.dumps(model, protocol=5)
    if not PARAM.exists():
        PARAM.write_bytes(data)
    if data != PARAM.read_bytes():
        raise ValueError("Weights changed")
    seal(
        RULE,
        dict(
            **result,
            train=len(fit),
            validation=len(val),
            counts=model["labels"],
            additions=dict(additions),
            weights=dict(
                zip(
                    model["names"],
                    model["forest"].feature_importances_.round(6).tolist(),
                    strict=True,
                )
            ),
            files=files(__file__, PARAM, train.__file__, train.record("fit"), rough.LOCK),
        ),
    )
    print(result["chosen"], model["labels"], dict(additions))


if __name__ == "__main__":
    main()

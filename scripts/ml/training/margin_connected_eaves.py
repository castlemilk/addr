"""Choose the spatial allowance for a contiguous cut using separate development masks."""

from pathlib import Path

import joblib

from .. import roof_connected_spans as model
from . import extend_connected_eaves as extra
from .reserve_connected_eaves import OUT, check, digest, read, save

REPORT = OUT / "margin.json"


def test(group):
    if group not in ("train", "calibration"):
        raise ValueError(group)
    info = read(extra.EXTRA)["groups"][group]
    file = Path(info["file"])
    if digest(file) != info["sha"]:
        raise ValueError(file)
    trials = []
    for i in (0, 1, 2, 3, 4, 5, 6, 8):
        trials.append(dict(m=i * 0.125, n=0, bad=0, retained=0.0, unsupported=0.0, controls=0))
    for r, b, y in joblib.load(file):
        raw = {k: v for k, v, _ in r["options"] + b["choices"]}
        if "native" not in raw or "cover" not in raw:
            continue
        p, g = r["p"], r["g"]
        if r["kind"] == "upper":
            y = p
        for trial in trials:
            q = model.pocket(p, raw["cover"], raw["native"], g, trial["m"])
            if q.equals(p):
                continue
            lost = (p - q) & y
            extraArea = ((p - q) - y).area * g * g
            trial["n"] += 1
            trial["controls"] += int(p.equals(y))
            trial["retained"] += lost.area * g * g
            trial["unsupported"] += extraArea
            trial["bad"] += int(lost.area > 0.35 * (p - q).area)
    for trial in trials:
        trial["utility"] = trial["unsupported"] - 4 * trial["retained"]
    return trials


def main():
    check()
    train = test("train")
    cal = test("calibration")
    # Paid four times for losing covered area. Must improve on both groups.
    good = [
        z
        for z, t in zip(train, cal, strict=True)
        if t["utility"] > 0 and z["utility"] > 0 and not t["controls"]
    ]
    win = max(good, key=lambda x: x["utility"])["m"] if good else None
    print(win, cal)
    save(
        REPORT,
        dict(
            train=train,
            validation=cal,
            margin=win,
            files={
                str(f): digest(f) for f in [Path(__file__), Path(model.__file__), extra.EXTRA]
            },
        ),
    )


if __name__ == "__main__":
    main()

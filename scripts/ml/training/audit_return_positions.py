"""Report end placement separately from whether a surface was linked to the building."""

import numpy as np
from shapely import from_wkt

from .collect_return_profiles import DEST, TESTS, WORK, digest, read, records, write
from .judge_return_drawings import check, targets
from .train_lower_returns import target
from .train_return_selector import examples, live


def calibration():
    _, _, w = live.load()
    for r in examples("validation"):
        t = r["truth"]
        if t is None:
            continue
        new = live.choose(r["p"], r["g"], r["a"], r["f"], r["band"], w)
        delta = new.get("shift", [0, 0, 0])
        yield (t, delta)


def historical():
    results = read(WORK / "standard-scores.json")
    for g in TESTS:
        check(g)
        info = {r["index"]: r for r in results if r["group"] == g}
        drawn = read(WORK / (g + "-endpoints.json"))
        rows, old = records(g)
        for i, (r, (t, _near)) in enumerate(zip(rows, targets(g), strict=True)):
            if not info[i]["focus"]:
                continue
            a = drawn.get(str(i), {}).get("fitted", old[i])
            p = from_wkt(r["p"])
            truth = target(
                p, r["edge"], np.asarray(r["ring"]), r["g"], from_wkt(t["reference"]).difference(p)
            )
            yield dict(
                id=info[i]["id"],
                status=info[i]["why"],
                shift=a.get("shift", [0, 0, 0]),
                referenceShift=truth.tolist() if truth is not None else None,
            )


def stats(pairs):
    t, z = map(np.array, zip(*pairs, strict=True))

    def errors(a):
        return dict(
            mean=float(a.mean()),
            twoEnds=float(a[:, :2].mean()),
            outer=float(a[:, 2].mean()),
            withinHalfMetre=int((a <= 0.5).sum()),
            bothEndsWithinHalfMetre=int((a[:, :2].max(1) <= 0.5).sum()),
        )

    a = np.abs(t)
    b = np.abs(t - z)
    return dict(
        positions=t.size,
        better=int((b < a - 1e-6).sum()),
        worse=int((b > a + 1e-6).sum()),
        before=errors(a),
        after=errors(b),
    )


def run():
    held = list(historical())
    if len(held) != 23:
        raise ValueError("Different historical cases")
    values = dict(
        validation=stats(list(calibration())),
        original=stats(
            [(r["referenceShift"], r["shift"]) for r in held if r["referenceShift"] is not None]
        ),
    )
    print(values)
    write(
        DEST / "positions.json",
        dict(summary=values, drafts=held, weights=digest(DEST / "model.json")),
    )


if __name__ == "__main__":
    run()

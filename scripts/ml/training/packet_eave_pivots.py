"""Reuse untouched photos with new artificial outline errors. The judge owns their targets."""

from shapely import Polygon

from . import samples_eave_pivots as synth
from .data_level_contours import dump
from .reserve_eave_pivots import INPUT, WORK, read, seal, verify

EXTRA = WORK / "extra-inputs.json"
GOLD = WORK / "simulated.json"


def main():
    verify()
    rows = read(INPUT)["rows"]
    # The parent grouped artificial data by intact input, then shift, then local edits.
    # Identify those intact drawing seeds using the parent synthetic roster only.
    from .reserve_eave_pivots import base

    data = read(base.WORK / "artificial-truth.json")
    extra = {}
    gold = {}
    for k, z in data.items():
        if z["mode"] != "intact":
            continue
        r = rows[k]
        assert r["start"] == z["target"]
        for mode, p in synth.damaged(Polygon(*r["start"]), r["g"], k + "outset"):
            if mode in ("intact", "shift"):
                continue
            idx = f"test{len(extra):04d}"
            extra[idx] = dict(source=r["source"], g=r["g"], start=dump(p), peers=[])
            gold[idx] = dict(target=r["start"], mode=mode, scope=z["scope"])
    seal(EXTRA, extra)
    seal(GOLD, gold)
    print(len(extra))


if __name__ == "__main__":
    main()

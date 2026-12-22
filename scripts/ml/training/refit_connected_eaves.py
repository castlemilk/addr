"""Fit the selector to both single and multi-tier footprints, with distinct output contracts."""

from pathlib import Path

import joblib

from . import extend_connected_eaves as extra
from . import select_connected_eaves as init
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

FIT = OUT / "refit.json"
WEIGHTS = WORK / "refit.joblib"


def features(group):
    if group not in ("train", "calibration"):
        raise ValueError(group)
    meta = read(extra.EXTRA)
    entry = meta["groups"][group]
    if meta["source"] != extra.signature() or digest(Path(entry["file"])) != entry["sha"]:
        raise ValueError("Unsealed extra examples")
    whole, upper = init.examples(group)
    levels = 0
    for r, b, y in joblib.load(entry["file"]):
        options, tiers = init.alternatives(r, b)
        p = r["p"]
        # Full cover remains correct when the target is a subset. Teach the two tasks independently.
        if r["kind"] == "upper":
            assert 0.36 < y.area / p.area < 0.98
            levels += 1
            upper.append(("split", [(v, init.outcome(p, q, y, r["g"])) for _, q, v in tiers]))
            y = p
        whole.append(
            (
                "intact" if y is p else "rough",
                [(v, init.outcome(p, q, y, r["g"])) for _, q, v in options],
            )
        )
    if (
        levels != entry["levels"]
        or levels < 100
        or not any(k == "split" and items for k, items in upper)
    ):
        raise ValueError("Missing positive level support")
    print(group, levels, len(whole), len(upper))
    return whole, upper


def verify():
    check()
    cfg = read(FIT)
    for f, h in cfg["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return cfg, joblib.load(WEIGHTS)


def main():
    check()
    if FIT.exists() or WEIGHTS.exists():
        raise FileExistsError(FIT)
    train = features("train")
    calibration = features("calibration")
    pairs = [init.fit(a, b) for a, b in zip(train, calibration, strict=True)]
    joblib.dump(tuple(pair[0] for pair in pairs), WEIGHTS, compress=2)
    files = [
        extra.EXTRA,
        init.FIT,
        Path(__file__),
        Path(init.__file__),
        Path(init.partition.__code__.co_filename),
        WEIGHTS,
    ]
    for a in read(init.FIT)["files"]:
        if digest(Path(a)) != read(init.FIT)["files"][a]:
            raise ValueError(a)
    info = dict(full=pairs[0][1], upper=pairs[1][1], files={str(f): digest(f) for f in files})
    save(FIT, info)
    for name in ("full", "upper"):
        print(name, info[name]["chosen"], info[name]["review"])


if __name__ == "__main__":
    main()

"""Lock predictions for a declared wave. No survey comparisons or access to test labels."""

from pathlib import Path

import numpy as np
from shapely import from_wkt

from .collect_return_profiles import (
    CACHE,
    DEST,
    DEV,
    GROUPS,
    PAST,
    PREVIOUS,
    WORK,
    digest,
    read,
    records,
    write,
)
from .review_roof_student import verify_extra
from .train_return_selector import bank, live


def fixed():
    model = read(DEST / "selector.json")
    if model["versions"] != live.versions():
        raise ValueError("Detector changed")
    if read(DEST / "returns.json")["model"] != digest(DEST / "returns.npz"):
        raise ValueError("Bad edges")
    # An extra recall comparison, fixed by validation precision before seeing any fresh labels.
    choices = [r for r in model["calibration"] if r["hits"] and r["hits"] >= 0.6 * r["added"]]
    second = max(choices, key=lambda r: (r["hits"], -r["false"], r["limit"]))
    return dict(
        selector=digest(DEST / "selector.json"),
        features=digest(DEST / "returns.json"),
        strict=model["limit"],
        expanded=second["limit"],
        strong=0.17,
        rule=digest(Path(__file__)),
    )


def wave(g, settings):
    rows, old = records(g)
    if g in GROUPS:
        x = np.load(WORK / (g + ".npy"))
    elif g == "check":
        x = np.load(CACHE / (g + ".npy"))
    else:
        x = np.load(CACHE / (g + "-photo.npz"))["x"]
    proposals = bank(g)
    weights = read(DEST / "selector.json")
    out = {}
    for f in proposals:
        i = f["index"]
        r = rows[i]
        if r["uid"] != f["uid"]:
            raise ValueError("Mismatched roof")
        v = x[r["position"]]
        band = live.previous.darkness(v[62], v[63])
        p = from_wkt(r["p"])
        z = {}
        for name in ("strict", "expanded", "unrestricted", "fitted"):
            a = live.choose(
                p,
                r["g"],
                old[i],
                f,
                band,
                dict(
                    weights,
                    limit=settings["expanded" if name in ("fitted", "unrestricted") else name],
                    strong=settings["strong"] if name in ("fitted", "unrestricted") else None,
                    checkArea=name == "fitted",
                ),
            )
            if a is not old[i]:
                z[name] = a
        out[i] = dict(
            uid=r["uid"],
            score=live.probability(p, r["g"], f, weights),
            closed=live.closure(f),
            isolated=bool(live.isolated(f)),
            dark=bool(band > weights["dark"]),
            **z,
        )
    file = WORK / (g + "-endpoints.json")
    write(file, out)
    return dict(
        predictions=digest(file),
        evidence=digest(WORK / (g + "-fit.json")),
        baseline=digest((WORK if g in GROUPS else CACHE) / (g + "-guarded.json")),
        rows=len(rows),
    )


def freeze(group):
    verify_extra()
    if group not in GROUPS:
        raise ValueError("Unknown test")
    settings = fixed()
    dev = {r["uid"] for k in DEV for r in records(k)[0]}
    groups = (*PAST, group) if group == "trial" else (group,)
    prior = (
        {r["uid"] for k in (*PAST, "trial") for r in records(k)[0]} if group == "confirm" else set()
    )
    if group == "trial":
        write(DEST / "model.json", settings)
        local = PREVIOUS / "predictions.json"
        original = read(local)
        # The local tiles have incomplete neighbours and no aligned height feed.
        if any(a["action"] in ("check", "draw", "prior draft") for a in records("local")[1]):
            raise ValueError("Local route changed")
        write(
            DEST / "predictions.json",
            dict(original, base=digest(local), model=digest(DEST / "model.json")),
        )
    elif read(DEST / "model.json") != settings:
        raise ValueError("Changed model for confirmation")
    sums = {}
    for g in groups:
        ids = {r["uid"] for r in records(g)[0]}
        if ids & (dev | prior):
            raise ValueError(("Repeated roof", g))
        prior.update(ids)
        sums[g] = wave(g, settings)
    write(
        DEST / group / "sealed.json",
        dict(
            results=sums,
            allocation=digest(DEST / group / "reserve.json"),
            weights=digest(DEST / "model.json"),
            local=digest(DEST / "predictions.json"),
        ),
    )
    print(
        group, settings["strict"], settings["expanded"], [(g, a["rows"]) for g, a in sums.items()]
    )


if __name__ == "__main__":
    import sys

    freeze(sys.argv[1])

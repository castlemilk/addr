"""Verify both incident edges and the shared roof axis before accepting a pivot."""

import pickle

from . import angle_eave_pivots as a
from . import assess_eave_pivots as checked
from . import predict_eave_pivots as core
from .reserve_eave_pivots import INPUT, OUT, WORK, confirm, files, read, seal

PRED = WORK / "joint-stable.json"
LOCK = OUT / "joint-stable-lock.json"
CONFIG = OUT / "calibration.json"


def supported(row):
    j = a.choose(row)
    if j is None:
        return None
    x = row["offers"][j]["x"]
    # Score of the weaker return must increase and overall alignment to the roof axes improve.
    if x["gain6"] <= 0 or x["gain8"] >= 0:
        return None
    return j


def calibrate(model):
    # The confidence-only sweep on calibration could not clear the false-cut check.
    rows = pickle.loads(a.general.collect.DATA.read_bytes())["validation"]
    for r in rows:
        r["offers"] = a.restrict(r["offers"])
    a.rank(rows, model)
    ready = [r for r in rows if supported(r) is not None]
    curve = a.general.calibrate(ready, "score")
    sites = {
        r["key"] for r in ready if r["offers"][supported(r)]["score"] >= curve["rule"]["threshold"]
    }
    seal(CONFIG, dict(curve=curve, roofs=sorted(sites), accept=len(sites) >= 3))
    return read(CONFIG)


def signature():
    return files(checked.SCORE, checked.rev.LOCK, a.RULE, CONFIG, __file__, PRED)


def main():
    core.check()
    confirm(read(checked.rev.LOCK)["files"])
    confirm(read(a.RULE)["files"])
    net = pickle.loads(a.MODEL.read_bytes()).set_params(n_jobs=1)
    cal = calibrate(net)
    print(cal["roofs"], cal["curve"]["rule"], cal["accept"])
    threshold = cal["curve"]["rule"]["threshold"]
    rows = read(INPUT)["rows"] | read(core.proposal.EXTRA)
    bank = pickle.loads(core.proposal.BANK.read_bytes())
    output = read(checked.rev.PRED)
    for k, r in rows.items():
        r["offers"] = a.restrict(bank[k])
    a.rank(list(rows.values()), net)
    for k, r in rows.items():
        z = output[k]
        z["picks"]["checked"] = z["picks"]["final"]
        i = a.general.best(r)
        if i is None:
            z["picks"]["angle"] = None
            continue
        best = r["offers"][i]
        z["picks"]["angle"] = best["idx"]
        z["angleScore"] = round(best["score"], 7)
        if not cal["accept"] or z["picks"]["final"] is not None or z["reason"] != "low support":
            continue
        if supported(r) is not None and best["score"] >= threshold and not best["block"]:
            z["picks"]["final"] = best["idx"]
            z["final"] = best["shape"]
            z["reason"] = "joint support"
    core.resolve(rows, output)
    seal(PRED, output)
    seal(LOCK, dict(files=signature()))
    print(sum(x["reason"] == "joint support" for x in output.values()), "pivots")


if __name__ == "__main__":
    main()

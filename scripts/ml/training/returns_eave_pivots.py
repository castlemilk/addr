"""Post-review check of measured intersections versus inferred perpendicular turns."""

import pickle
from collections import Counter

from . import predict_eave_pivots as first
from . import select_eave_pivots as sel
from .reserve_eave_pivots import INPUT, OUT, WORK, confirm, files, read, seal

RULE = OUT / "returns.json"
PRED = WORK / "revised.json"
LOCK = OUT / "revised-lock.json"


def measured(o):
    f = o["x"]
    # Restore the position of one damaged joint at the crossing of its two measured sides.
    # Both incoming directions must be long enough to move in the parent model.
    return o["kind"] == "meet" and f["delta"] == 0 and f["pins"] > 0.65 and f["gain10"] < -0.5


def protect(o):
    # Projecting a perpendicular is weaker evidence than a supported return already in the chain.
    f = o["x"]
    return o["kind"] == "return" and f["delta"] != 0 and f["old13"] > 0


def calibrate(net, rules):
    rows = pickle.loads(sel.collect.DATA.read_bytes())["validation"]
    for row in rows:
        for offer in row["offers"]:
            offer["block"] = ""
    sel.rate(rows, rules["columns"], net)
    measured_rows = [r for r in rows if r["offers"] and measured(r["offers"][sel.best(r)])]
    # Include unaltered and shifted controls as negatives even if none qualify for this branch.
    curve = sel.calibrate(measured_rows, "score")
    n = len({r["key"] for r in measured_rows})
    threshold = curve["rule"]["threshold"] if n >= 4 else rules["thresholds"]["hinge"]

    def evaluate(revise):
        updated = []
        for r in rows:
            j, _ = decide(r, rules, threshold, revise)
            if j is None:
                continue
            updated.append(dict(r, offers=[r["offers"][j]]))
        return sel.assessment(updated, -2)

    return dict(
        calibration=curve,
        threshold=threshold,
        sites=n,
        first=evaluate(False),
        revised=evaluate(True),
    )


def decide(r, rules, t, revise=True):
    picks, reason = first.choose(r, rules)
    i = picks["learned"]
    if revise and i is not None:
        o = r["offers"][i]
        if protect(o):
            return None, "preserve right angle"
        if measured(o) and not o["block"] and o["score"] >= t:
            return i, "supported crossing"
    return picks["final"], reason


def signature():
    return files(first.LOCK, OUT / "results.json", OUT / "returns.md", __file__, PRED, RULE)


def main():
    first.check()
    confirm(read(first.LOCK)["files"])
    net = pickle.loads(sel.WEIGHTS.read_bytes())
    rules = read(sel.RULES)
    test = calibrate(net, rules)
    seal(RULE, test)
    print(test["threshold"], test["sites"], test["first"], test["revised"])
    if test["revised"].get("harm", 0) > 0:
        raise ValueError("Calibration failed")
    rows = read(INPUT)["rows"] | read(first.proposal.EXTRA)
    bank = pickle.loads(first.proposal.BANK.read_bytes())
    predictions = read(first.PRED)
    # Use the same frozen scores for every roof. Never substitute a less certain runner up.
    for k, row in rows.items():
        rec = predictions[k]
        for o, score in zip(bank[k], rec["scores"], strict=True):
            o["score"] = score[0]
            o["simple"] = o["x"]["gain3"] - 0.035 * o["x"]["distance"]
        row["offers"] = bank[k]
        i, reason = decide(row, rules, test["threshold"])
        if i is not None and i != rec["picks"]["learned"]:
            raise ValueError("Unexpected rank change")
        rec["picks"]["trial"] = rec["picks"]["final"]
        rec["picks"]["final"] = i
        rec["reason"] = reason
        rec["final"] = bank[k][i]["shape"] if i is not None else row["start"]
    first.resolve(rows, predictions)
    seal(PRED, predictions)
    seal(LOCK, dict(files=signature()))
    print(Counter(r["reason"] for r in predictions.values()))


if __name__ == "__main__":
    main()

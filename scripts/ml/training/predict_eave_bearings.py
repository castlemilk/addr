"""Select one safe outline and separately record the two ablations and raw winner."""

import pickle
from collections import Counter
from pathlib import Path

from . import corner_eave_bearings as corner
from . import offer_eave_bearings as proposals
from . import train_eave_bearings as model
from .predict_run_offsets import resolve
from .reserve_eave_bearings import (
    INPUT,
    OUT,
    SPLIT,
    WORK,
    confirm,
    files,
    parent,
    read,
    seal,
    verify,
)

PRED = WORK / "predictions.json"
LOCK = OUT / "predictions-lock.json"
D = Path(__file__).parent


def check():
    verify()
    for f in (
        model.RULES,
        proposals.LOCK,
        model.coll.MANIFEST,
        model.extra.LOG,
        corner.RULE,
        corner.LOCK,
    ):
        confirm(read(f)["files"])


def signatures():
    return files(
        SPLIT,
        INPUT,
        model.RULES,
        corner.RULE,
        corner.LOCK,
        proposals.LOCK,
        PRED,
        OUT / "validation.md",
        __file__,
        resolve.__code__.co_filename,
        D / "judge_eave_bearings.py",
        D / "judge_eave_pivots.py",
        D / "judge_level_contours.py",
        D / "judge_whole_eaves.py",
        D / "score_eave_routing.py",
        parent.WORK / "checked.json",
    )


def choose(offers, rules):
    row = dict(offers=offers)

    def eligible(key):
        j = model.best(row, key)
        return j if j is not None and offers[j][key] > 0 and not offers[j]["block"] else None

    best = model.best(row)
    picks = dict(
        simple=eligible("simple"),
        visual=eligible("visual"),
        learned=best,
        edge=None,
        frame=None,
        final=None,
    )
    if best is None:
        return picks, "no option"
    for branch in ("frame", "edge"):
        j = model.best(row, "score", branch)
        if j is None:
            continue
        o = offers[j]
        if o["score"] >= rules["branches"][branch]["threshold"] and not o["block"]:
            picks[branch] = j
    o = offers[best]
    name = model.family(o)
    if o["block"]:
        return picks, o["block"]
    if picks[name] is None:
        return picks, "withheld " + name
    picks["final"] = best
    return picks, o["kind"]


def merge(picks, reason, choices, added, threshold):
    # Compare pre-calibrated branches, never fall through a blocked winner.
    picks["corner"] = None
    if not added:
        return picks, reason
    i = len(choices)
    choices.extend(added)
    j = max(range(i, len(choices)), key=lambda ix: choices[ix]["score"])
    o = choices[j]
    if o["score"] >= threshold and not o["block"]:
        picks["corner"] = j
    if picks["learned"] is None or o["score"] > choices[picks["learned"]]["score"]:
        picks["learned"] = j
        picks["final"] = picks["corner"]
        reason = o["block"] or ("withheld corner" if picks["corner"] is None else "corner")
    return picks, reason


def bank():
    a = pickle.loads(proposals.BANK.read_bytes())
    b = pickle.loads(corner.BANK.read_bytes())
    if a.keys() != b.keys():
        raise ValueError("Corner roster mismatch")
    return a, b


def predict(rows, bank, net, rules):
    bank, extra = bank
    arc = read(corner.RULE)
    corner.rate(
        [dict(offers=extra[k]) for k in rows], arc["names"], pickle.loads(corner.MODEL.read_bytes())
    )
    if rows.keys() != bank.keys():
        raise ValueError("Roster mismatch")
    model.rate([dict(offers=bank[k]) for k in rows], rules["columns"], net)
    results = {}
    for k, row in rows.items():
        choices = bank[k]
        picks, reason = choose(choices, rules)
        picks, reason = merge(picks, reason, choices, extra[k], arc["calibration"]["threshold"])
        i = picks["final"]
        results[k] = dict(
            picks=picks,
            reason=reason,
            final=row["start"] if i is None else choices[i]["shape"],
            scores=[[o["score"], o["risk"]] for o in choices],
        )
    resolve(rows, results)
    return results


def replay():
    check()
    return predict(
        read(INPUT)["rows"],
        bank(),
        pickle.loads(model.MODEL.read_bytes()),
        read(model.RULES),
    )


def main():
    results = replay()
    seal(PRED, results)
    seal(LOCK, dict(files=signatures()))
    print(Counter(z["reason"] for z in results.values()))


if __name__ == "__main__":
    main()

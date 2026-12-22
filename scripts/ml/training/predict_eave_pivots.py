"""Seal all drawing choices before the separate judge reads any labels."""

import pickle
from collections import Counter

from . import offer_eave_pivots as proposal
from . import select_eave_pivots as rule
from .predict_run_offsets import resolve
from .reserve_eave_pivots import INPUT, OUT, WORK, confirm, files, read, seal, verify

PRED = WORK / "drawings.json"
LOCK = OUT / "predictions-lock.json"


def choose(row, rules):
    os = row["offers"]
    j = rule.best(row)
    p = rule.best(row, "simple")
    if j is None:
        return dict.fromkeys(["simple", "visual", "learned", "pivot", "final"]), "no proposal"
    top = os[j]
    pivot = max(
        (i for i in range(len(os)) if os[i]["kind"] in ("pivot", "joint")),
        key=lambda i: os[i]["score"],
        default=None,
    )
    picks = dict(visual=p, learned=j, pivot=pivot)
    picks["simple"] = (
        p
        if not os[p]["block"]
        and os[p]["simple"] >= rules["validation"]["simple"]["rule"]["threshold"]
        else None
    )
    reason = top["block"]
    if not reason and top["score"] < rules["thresholds"][rule.family(top)]:
        reason = "low support"
    picks["final"] = None if reason else j
    return picks, reason or top["kind"]


def check():
    verify()
    confirm(read(proposal.LOCK)["files"])
    confirm(read(rule.RULES)["files"])


def signatures():
    return files(
        INPUT,
        proposal.LOCK,
        proposal.EXTRA,
        rule.RULES,
        __file__,
        resolve.__code__.co_filename,
        PRED,
    )


def predict(rows, options, net, rules):
    for k, v in rows.items():
        v["offers"] = options[k]
    rule.rate(list(rows.values()), rules["columns"], net)
    results = {}
    for k, r in rows.items():
        picks, reason = choose(r, rules)
        ix = picks["final"]
        results[k] = dict(
            picks=picks,
            reason=reason,
            final=r["start"] if ix is None else options[k][ix]["shape"],
            scores=[[round(o["score"], 7), round(o["risk"], 7)] for o in options[k]],
        )
    resolve(rows, results)
    return results


def main():
    check()
    rules = read(rule.RULES)
    net = pickle.loads(rule.WEIGHTS.read_bytes())
    data = read(INPUT)["rows"] | read(proposal.EXTRA)
    bank = pickle.loads(proposal.BANK.read_bytes())
    results = predict(data, bank, net, rules)
    seal(PRED, results)
    seal(LOCK, dict(files=signatures()))
    print(Counter(z["reason"] for z in results.values()))


if __name__ == "__main__":
    main()

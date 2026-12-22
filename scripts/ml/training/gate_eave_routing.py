"""Verify this trial's comparisons and fail an attempted promotion if harms remain."""

import argparse
from collections import Counter

from . import scope_eave_routing as scope
from .reserve_eave_routing import OUT, digest, read, verify


def limits(report, checks, group, extent, strips):
    reasons = []
    totals = report["totals"]
    if totals["fresh"]["route"]["misses"] >= totals["fresh"]["chosen"]["misses"]:
        reasons.append("no gain on readable fresh originals")
    if report["unscored"] and any(v["move"] for v in report["unscored"]):
        reasons.append("unscored movement")
    if totals["clean"]["route"]["misses"] or totals["protected"]["route"]["misses"]:
        reasons.append("lost protected input")
    for part in ("cut", "grow", "diagonal", "replay", "fresh"):
        lost = report["paired"][part]["chosen"]["lost"]
        if lost:
            reasons.append(f"{len(lost)} previously passing {part} examples lost")
        if totals[part]["route"]["falseAdd"] > totals[part]["chosen"]["falseAdd"]:
            reasons.append(f"extra false additions on {part}")
    n = totals["local_accepted"]["route"]["misses"]
    if n:
        reasons.append(f"{n} accepted outlines harmed by applying proposed shifts")
    if any(row["pair"]["displayPx"] is None for row in checks["answers"]):
        reasons.append("unconfirmed local shifts")
    if any(row["afterM2"] for row in extent["audit"]):
        reasons.append("missing image context")
    if any(row["hypothetical"]["falseAdd"] for row in strips["rows"]):
        reasons.append("material continuation beyond reference")
    if any(row["overlay"] for row in group["unresolved"]):
        reasons.append("unresolved shared perimeter")
    return reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-clear", action="store_true")
    args = parser.parse_args()
    verify()
    if (
        read(scope.LOCK) != scope.signature()
        or read(scope.judge.run.LOCK) != scope.judge.run.signature()
    ):
        raise ValueError("Input or program changed")

    def load(name):
        return read(OUT / (name + ".json"))

    def match(key, name):
        if key != digest(OUT / (name + ".json")):
            raise ValueError("Changed " + name)

    report = load("report")
    match(report["lock"], "locked")
    match(report["stress"], "stress")
    match(report["labels"], "independent")
    for key, rows in report["grouped"].items():
        if scope.judge.summary(rows) != report["totals"][key]:
            raise ValueError("Inconsistent totals for " + key)
    original = load("scope-score")
    match(original["lock"], "scope-lock")
    group = original["results"]["confirmation"]
    match(group["labels"], "confirmation/independent")
    if (
        len(group["scored"]) + len(group["unresolved"])
        != load("confirmation/reservation")["size"]
        or scope.judge.summary(group["scored"]) != group["summary"]
    ):
        raise ValueError("Missing confirmations")
    match(load("contact-score")["source"], "contact")
    match(load("contact")["parent"], "scope-lock")
    checks, extent, strips = load("review"), load("extent"), load("strip-score")
    match(checks["context"], "context")
    match(checks["display"], "display")
    match(load("display")["captures"], "captures")
    match(extent["inputs"], "extent-inputs")
    match(strips["source"], "native-strips")
    match(load("native-strips")["inputs"], "strips")
    if not checks["reviewOnly"] or strips["applied"] or not load("contact-score")["replayOnly"]:
        raise ValueError("Inconsistent review mode")
    codes = {a["code"] for a in extent["audit"]}
    if (
        len(codes) != 190
        or codes != set(load("native-strips")["flags"])
        or Counter(a["group"] for a in extent["audit"]) != {"edited": 56, "accepted": 134}
    ):
        raise ValueError("Missing local inputs")
    reasons = limits(report, checks, group, extent, strips)
    print("Hold" if reasons else "Ready for review")
    for item in reasons:
        print("-", item)
    if args.require_clear and reasons:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

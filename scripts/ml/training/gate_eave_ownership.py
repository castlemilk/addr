"""Verify saved assessment, split, map and protected outlines without updating any decisions."""

import argparse
from pathlib import Path

from . import diagnose_eave_ownership as audit
from . import isolate_eave_ownership as final
from .reserve_eave_ownership import OUT, PRIOR, WORK, digest, read

PIN = "7631ebee41bb42bfbbe766f542d1e434f33fab1f90728fddd30d28e3bb7a7135"
DIAGNOSIS = "39fc016f0227f872c523c37b968488391577c3071b5e29c95b4de6464d4ba9b5"
BLIND = "bada84d6f2dfedcec437e60c758304da031cc694d7e6130fe5b104097d528178"


def verify():
    from . import stress_eave_ownership as stress

    summary = OUT / "stress.json"
    if digest(summary) != "9977ae4658bdeb11d195d8ad3705f76e91d5c3b78a076413e84e7d28a136d52a":
        raise ValueError("Stress scores changed")
    if digest(WORK / "stress.json") != read(summary)["lock"] or read(WORK / "stress.json")[
        "program"
    ] != digest(Path(stress.__file__)):
        raise ValueError("Unverified stress replay")
    if (
        digest(final.RESULT) != PIN
        or digest(OUT / "diagnosis.json") != DIAGNOSIS
        or digest(OUT / "blind.json") != BLIND
        or read(OUT / "diagnosis.json")["code"] != digest(Path(audit.__file__))
    ):
        raise ValueError("Changed assessment")
    if final.signature() != read(final.LOCK):
        raise ValueError("Unverified lock")
    for module in (final.last, final.check.hold):
        _, ids = module.inputs() if module is final.last else module.rows()
        if ids != read(module.MANIFEST)["cases"]:
            raise ValueError("Changed membership")
    main = read(OUT / "map-inputs.json")
    if (
        digest(WORK / "peers.json") != main["sha"]
        or digest(Path(final.check.run.maps.source.__file__)) != main["source"]
    ):
        raise ValueError("Original map changed")
    for manifest in [main, read(final.last.MANIFEST), read(final.check.hold.MANIFEST)]:
        if any(digest(Path(p)) != sha for p, sha in manifest["maps"].items()):
            raise ValueError("Map changed")
    for result, scores, lock in [
        (final.RESULT, "isolated-scores", final.LOCK),
        (OUT / "comparison.json", "follow-scores", final.check.LOCK),
        (OUT / "report.json", "detailed", final.check.run.LOCK),
    ]:
        record = read(result)
        if (
            digest(lock) != record["lock"]
            or digest(WORK / (scores + ".json")) != record["details"]
        ):
            raise ValueError("Score drift")
    entries = read(final.RECORD)
    parent = {v["code"]: v for v in read(PRIOR / "extent.json")["audit"]}
    if len(entries) != 190 or {v["code"] for v in entries} != parent.keys():
        raise ValueError("Coverage")
    veto = []
    for r in entries:
        item = parent[r["code"]]
        if "trial" in r["actions"] and (
            item["number"] in (227, 238) or item["group"] == "accepted"
        ):
            veto.append("protected input")
    summary = read(final.RESULT)
    for name, group in summary["metrics"].items():
        a = group["metrics"]["input"]
        b = group["metrics"]["trial"]
        if (
            group["worse"]
            or group["lostPass"]
            or group["crossings"]
            or group["conflict"]
            or b["extra"] > a["extra"]
        ):
            veto.append(name)
    for name in ("local_edited", "replica_corner", "replica_archived"):
        if not summary["metrics"][name]["passGains"]:
            veto.append("no new pass on " + name)
    if sorted(veto) != sorted(summary["veto"]):
        raise ValueError("Inconsistent decision")
    for name, b in read(OUT / "stress.json")["metrics"].items():
        if b["worse"] or b["false"] or b["after"] > b["before"]:
            veto.append("stress " + name)
    return veto


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-clear", action="store_true")
    args = parser.parse_args()
    reasons = verify()
    print("Hold" if reasons else "Eligible for review", *reasons, sep="\n")
    if reasons and args.require_clear:
        raise SystemExit(1)

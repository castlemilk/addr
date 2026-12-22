"""Check both forecast locks and refuse promotion if a cohort or protected shape regresses."""

import argparse
from pathlib import Path

from . import audit_stepped_eaves as audit
from .train_stepped_eaves import OUT, PRIOR, digest, read

PIN = "3599634ff2bab58b8b94061c43d1310ea59d920ecc38fbc4c743170cf58d4f22"


def verify():
    log = OUT / "audit.json"
    result = read(log)
    if digest(log) != PIN or result["audit"] != digest(Path(audit.__file__)):
        raise ValueError("Unverified report or audit")
    if result["lock"] != digest(audit.run.LOCK) or audit.run.signature() != read(audit.run.LOCK):
        raise ValueError("Model changed")
    if any(digest(OUT / file) != sha for file, sha in result["inputs"].items()):
        raise ValueError("Scoring inputs changed")
    maps = read(OUT / "other-buildings.json")
    if digest(Path(audit.mapped.maps.__file__)) != maps["implementation"] or any(
        digest(Path(path)) != sha for path, sha in maps["maps"].items()
    ):
        raise ValueError("Peer inputs changed")
    if (
        digest(audit.run.run.local.FOLDER / "local-labels.json")
        != read(PRIOR / "report.json")["localLabels"]
    ):
        raise ValueError("Local edits changed")
    cases = {a["number"]: a["code"] for a in read(PRIOR / "extent.json")["audit"]}
    rejected = []
    for name, group in result["scores"].items():
        a, b = group["scores"]["input"], group["scores"]["trial"]
        if group["issues"] or b["falseAdd"]:
            rejected.append(name + " has a false addition or level conflict")
        if name.endswith(("wing", "edited")):
            if b["misses"] >= a["misses"] or b["missing"] >= a["missing"] or b["iou"] <= a["iou"]:
                rejected.append(name + " failed to improve whole outlines")
            if b["extra"] > a["extra"]:
                rejected.append(name + " increased excess area")
        if name.startswith("local"):
            if {cases[227], cases[238]} & set(group["changes"]):
                rejected.append("Protected footprint moved")
        elif any(not maps["results"][key]["allowed"] for key in group["changes"]):
            rejected.append("Neighbour conflict")
    return rejected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-clear", action="store_true")
    args = parser.parse_args()
    reasons = verify()
    print("Hold" if reasons else "Eligible for review", *reasons, sep="\n")
    if reasons and args.require_clear:
        raise SystemExit(1)

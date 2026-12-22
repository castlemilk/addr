"""Close the run only if prior evidence, preflight, scores and review files agree."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from . import gate_eave_fascia as gate
from . import register_eave_fascia as register
from . import review_eave_fascia as review
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_eave_fascia import OUT, WORK

DECISION = OUT / "decision.json"


def verify():
    if (
        gate.signature() != read(gate.LOCK)
        or digest(gate.LOCK) != "f527faf7b5a8371b4f0cb83cc96a5be03c2e73fb17ce9dd4627b6be4b51f8dcc"
    ):
        raise ValueError("Different run")
    report = read(gate.REPORT)
    if report["lock"] != digest(gate.LOCK) or report["details"] != digest(
        WORK / "final-scores.json"
    ):
        raise ValueError("Score changed")
    if read(OUT / "reader.json") != review.independent() or read(OUT / "review-scores.json")[
        "lock"
    ] != digest(review.PLAN):
        raise ValueError("Review changed")
    names = {r["code"]: r["number"] for r in read(archive.PRIOR / "extent.json")["audit"]}
    frames = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(review.SKILL),
                str(OUT / "outlines.json"),
                str(register.REG),
                "--common-grid",
            ]
        )
    )
    peers = frames.pop("crossCapture")
    if frames != read(OUT / "flags.json"):
        raise ValueError("New flags")
    raw = read(gate.replay.run.LOCAL)
    scores = read(WORK / "final-scores.json")["local"]
    rings = read(OUT / "outlines.json")
    residual = {}
    clips = []
    kept = []
    for ent, r, s, f in zip(raw, rings, scores, frames["rows"], strict=True):
        key = r["code"]
        n = names[key]
        if not key == s["code"] == f["code"] == ent["input"]["code"]:
            raise ValueError("Record mismatch")
        if r["ring"] != ent["input"]["before"]:
            raise ValueError("Unexpected local modification")
        if n in (226, 227, 238, 243):
            kept.append(n)
        missed = s["values"]["after"]["maxM"] > 0.35
        if f.get("border"):
            clips.append(dict(number=n, miss=missed, sides=f["border"]))
        if s["group"] == "edited" and missed:
            residual[key] = dict(
                number=n,
                blocked="final check" if s["action"] == "review" else ent["input"]["route"],
            )
    if len(residual) != 47 or len(kept) != 4 or len(clips) != 10:
        raise ValueError("Incorrect count")
    veto = []
    for key, items in report["metrics"].items():
        if items["lost"]:
            veto.append([key, "regressions", len(items["lost"])])
        if items["after"]["falseCut"]:
            veto.append([key, "false cuts", items["after"]["falseCut"]])
        if key == "local-edited" and items["strict"]["misses"] <= items["after"]["misses"]:
            veto.append([key, "no automatic gain"])
    if not veto:
        raise ValueError("Unrecognised outcome")
    files = [
        Path(__file__),
        Path(register.__file__),
        Path(review.__file__),
        review.SKILL,
        gate.LOCK,
        gate.REPORT,
        register.REG,
        review.PLAN,
        OUT / "reader.json",
        OUT / "index.html",
        OUT / "review-scores.json",
        OUT / "flags.json",
        OUT / "outlines.json",
    ]
    return dict(
        decision="hold",
        production="unchanged",
        files={str(p): digest(p) for p in files},
        veto=veto,
        stage=dict(Counter(r["blocked"] for r in residual.values())),
        cases=residual,
        clipped=clips,
        protected=sorted(kept),
        overlaps=[
            dict(pair=[names[k] for k in r["pair"]], fraction=r["fraction"]) for r in peers
        ],
        next="Review full support across source crop boundaries. Reserve separate roof groups before fitting.",
    )


if __name__ == "__main__":
    d = verify()
    save(DECISION, d)
    print(digest(DECISION), d["decision"], d["veto"], d["stage"])

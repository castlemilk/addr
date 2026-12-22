"""Read-only replay and release decision. Any reproduction failure raises before judgment."""

from pathlib import Path

from . import challenge_eave_layers as challenge
from . import judge_eave_layers as judge
from . import score_eave_layers as score
from . import stable_eave_layers as stable
from .reserve_eave_layers import HOLD, OUT, PRIOR, digest, parent, read, save

PIN = "c6b6fc4ddc6d2c241dbae9965d601e2ff56a0c3093e2ccdac60cdc53a47528cc"
BLIND = "911aac1ee1a8a21e12d6722931912491940923f1383dd23f2ce14c4c61e5618a"
CHALLENGE = "dfb7c54aec407acdc596334cf46b80e6f0ea32a25c8a28ab5d7caeca49e2f616"


def verify():
    if (
        not parent.verify()
        or digest(judge.REPORT) != PIN
        or digest(OUT / "reads.json") != BLIND
        or digest(challenge.FILE) != CHALLENGE
    ):
        raise ValueError("Wrong version or changed independent assessment")
    if any(digest(Path(k)) != v for k, v in read(HOLD)["maps"].items()):
        raise ValueError("Changed neighbours")
    stored = read(judge.REPORT)
    stable.init()
    if list(stable.local(stable.heads)) != read(stable.OUTPUT):
        raise ValueError("Local replay changed")
    for module, file in [(score, score.CASES), (judge, judge.DETAILS)]:
        result, details = module.evaluate()
        if details != read(file) or {
            **result,
            ("matches" if module is score else "details"): digest(file),
        } != read(module.REPORT):
            raise ValueError("Metric replay changed")
    if challenge.checks() != read(challenge.FILE):
        raise ValueError("Different alignment or neighbour outcome")
    names = {e["number"]: e["code"] for e in read(PRIOR / "extent.json")["audit"]}
    results = {e["code"]: e for e in read(stable.OUTPUT)}
    for n in [226, 227, 238, 243]:
        r = results[names[n]]
        if r["decision"] != "protected" or "full" in r or r.get("layers"):
            raise ValueError("Protected record changed")
    a = stored["metrics"]["edited"]
    c = stored["metrics"]["accepted"]
    reasons = []
    if a["after"]["misses"] >= a["before"]["misses"] or a["after"]["iou"] <= a["before"]["iou"]:
        reasons.append("No paired gain")
    if a["overlap"] or a["lost"] or a["worse"] or a["after"]["falseAdd"] or c["changes"]:
        reasons.append("Local regression or conflict")
    if a["extraDelta"] > 0:
        reasons.append("More area outside local edits")
    if (
        stored["pooled"]["intact"]["after"]["wrong"]
        or stored["pooled"]["separate"]["after"]["wrong"]
    ):
        reasons.append("False assignment to a different level")
    if any(s["footprint"]["good"] == 0 for s in read(score.REPORT)["survey"].values()):
        reasons.append("No independent gain on complete supplied survey footprints")
    return reasons


if __name__ == "__main__":
    issues = verify()
    save(
        OUT / "decision.json",
        dict(
            comparison=PIN,
            source=digest(Path(__file__)),
            decision="hold" if issues else "review",
            reasons=issues,
        ),
    )
    print("Hold" if issues else "Review", issues)

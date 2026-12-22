"""Check locked forecasts, membership and the two separate release risks."""

from pathlib import Path

from . import judge_eave_shade as judge
from .reserve_eave_shade import OUT, archive, digest, read, save

PIN = "4db7a1c151653543a30d02a00ceaf30b8a9adff9670852591cfa7696e2042ea6"
RESULT = OUT / "decision.json"


def verify():
    if digest(judge.REPORT) != PIN or read(judge.run.LOCK) != judge.run.signature():
        raise ValueError("Wrong trial")
    r = read(judge.REPORT)
    if digest(judge.DETAIL) != r["details"] or digest(judge.run.LOCK) != r["lock"]:
        raise ValueError("Stale score or input lock")
    judge.run.infer.fit.load()
    for split in ("train", "calibration"):
        judge.run.infer.fit.table(split)
    local = r["metrics"]
    reasons = []
    edits = local["edited"]
    if edits["before"]["n"] != 56 or local["accepted"]["before"]["n"] != 134:
        raise ValueError("Not the full roster")
    if (
        local["accepted"]["changes"]
        or edits["after"]["falseCut"]
        or edits["after"]["falseAdd"]
        or edits["losses"]
    ):
        reasons.append("Damaged local footprint")
    if (
        edits["after"]["misses"] >= edits["before"]["misses"]
        or edits["after"]["iou"] <= edits["before"]["iou"]
    ):
        reasons.append("No paired local improvement")
    records = {x["code"]: x for x in read(judge.run.LOCAL)}
    protected = [
        x["code"]
        for x in read(archive.PRIOR / "extent.json")["audit"]
        if x["number"] in (226, 227, 238, 243)
    ]
    if len(protected) != 4 or any(records[k]["after"] != records[k]["before"] for k in protected):
        raise ValueError("Lost earlier repairs")
    detail = read(judge.DETAIL)
    cases = {x["code"][3:11]: x for rows in detail["scores"].values() for x in rows}
    focus = cases["25E90555"]["values"]["after"]
    if (
        not focus["found"]
        or focus["covered"] < 69
        or cases["40E02634"]["values"]["after"]["split"]
        or not cases["010E2B45"]["values"]["after"]["found"]
    ):
        reasons.append("Failed named level replays")
    for group, items in detail["scores"].items():
        for row in items:
            a, b = row["values"]["before"], row["values"]["after"]
            if (
                b["wrong"]
                and not a["wrong"]
                or b["iou"] < a["iou"]
                or a["found"]
                and not b["found"]
            ):
                reasons.append("Wrong split or lost area in " + group + " " + row["code"][3:11])
    harm = r["challenge"]["intact"]
    if harm["losses"] or harm["after"]["falseCut"]:
        reasons.append("Incorrect cuts on intact stress cases")
    independent = r["levels"]["additional"]["separate"]
    if (
        independent["before"]["found"] >= independent["after"]["found"]
        or independent["before"]["iou"] >= independent["after"]["iou"]
    ):
        reasons.append("No independent level improvement")
    unscored = []
    for name, rows in read(judge.run.LEVELS).items():
        ids = {x["code"] for x in detail["scores"][name]}
        unscored.extend(
            r["code"] for r in rows if r["before"] != r["after"] and r["code"] not in ids
        )
    if unscored:
        reasons.append("Unscored changes require independent verification")
    return dict(
        report=PIN,
        decision="hold" if reasons else "review",
        unscored=unscored,
        reasons=reasons,
        implementation=digest(Path(__file__)),
    )


if __name__ == "__main__":
    result = verify()
    save(RESULT, result)
    print(result["decision"], result["reasons"])

"""Report whole-roof translations as a diagnostic and refuse failed boundary changes."""

import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import challenge_eave_shadow_join as extra
from .collect_eave_shadow_join import OUT, WORK, archive, digest, old, read, save
from .score_eave_routing import grade, summary

first = extra.first
judge = extra.judge
DECISION = OUT / "decision.json"


def blind():
    data = {r["code"]: r for r in read(WORK / "read.json")}
    result = {}
    packet = read(WORK / "bundle.json")
    if len(data) != len(packet) or len(packet) != 20:
        raise ValueError("Incomplete photo read")
    for r in packet:
        code = r["code"]
        img = Image.open(WORK / "native" / (code + ".png")).convert("RGB")
        sha = hashlib.sha256(img.tobytes()).hexdigest()
        if sha != r["sha"] or data[code]["sha"] != sha or list(img.size) != r["size"]:
            raise ValueError("Incorrect review image")
        result[str(r["n"])] = data[code]
    return result


def check():
    first.verify()
    if extra.signatures() != read(extra.LOCK) or digest(judge.REPORT) != extra.PIN:
        raise ValueError("Unsealed trial")
    extra.paired.load()
    second = read(extra.REPORT)
    main = read(judge.REPORT)
    if second["lock"] != digest(extra.LOCK) or main["detail"] != digest(judge.SCORES):
        raise ValueError("Different outcomes")
    numbers = {r["code"]: r["number"] for r in read(archive.PRIOR / "extent.json")["audit"]}
    checks = read(OUT / "dense.json")
    angles = []
    anchors = 0
    for r, (_, y, v), forecast in zip(
        read(first.LOCAL), archive.prior.score.local_targets(), main["local"], strict=True
    ):
        if numbers[r["code"]] in (226, 227, 238, 243):
            if r["before"] != r["after"]:
                raise ValueError("Lost prior repair")
            anchors += 1
        if r["frame"] != "shift":
            continue
        audit = checks[r["code"]]
        if audit["sha"] != r["sha"] or v["code"] != r["code"]:
            raise ValueError("Mismatched source")
        p = Polygon(r["before"], r["holes"])
        shift = translate(p, *(d / r["g"] for d in audit["delta"]))
        angles.append(
            dict(
                code=r["code"],
                number=numbers[r["code"]],
                group=v["group"],
                decision=audit["decision"],
                values=dict(
                    before=forecast["values"]["before"],
                    move=grade(p, shift, y, r["g"]),
                    step=forecast["values"]["after"],
                ),
            )
        )
    if anchors != 4 or len(angles) != 54:
        raise ValueError("Lost cases")
    moves = {}
    for name in ("edited", "accepted"):
        group = [a for a in angles if a["group"] == name]
        moves[name] = dict(
            metrics=summary(group),
            signals=dict(Counter(a["decision"] for a in group)),
            worse=sum(a["values"]["move"]["iou"] < a["values"]["before"]["iou"] for a in group),
        )
    score = read(judge.SCORES)["levels"]
    focus = {x["code"][3:11]: x["values"]["after"] for x in score}
    if (
        not focus["25E90555"]["found"]
        or focus["25E90555"]["covered"] < 69
        or focus["40E02634"]["split"]
        or not focus["010E2B45"]["found"]
        or any(focus[k]["split"] for k in ("328E2949", "E137A919"))
    ):
        raise ValueError("Failed known cases")
    for r in read(old.LOCAL):
        k = r["code"]
        if k not in numbers:
            raise ValueError(k)
    reasons = []
    cases = main["metrics"]
    if cases["edited"]["after"]["n"] != 56 or cases["accepted"]["after"]["n"] != 134:
        raise ValueError("Lost local cases")
    if (
        cases["accepted"]["changes"]
        or cases["edited"]["losses"]
        or cases["edited"]["after"]["falseCut"]
        or cases["edited"]["after"]["falseAdd"]
    ):
        reasons.append("Local regression")
    if cases["edited"]["won"] <= cases["edited"]["lost"]:
        reasons.append("No improvement in local misses")
    if main["unknown"] or any(
        x["values"]["after"]["iou"] < x["values"]["before"]["iou"]
        or x["values"]["before"]["found"]
        and not x["values"]["after"]["found"]
        for x in score
    ):
        reasons.append("Lost or unverified surface")
    for name, record in second["summary"].items():
        for typ in ("trial", "after"):
            if record["intact"][typ]["falseCut"]:
                reasons.append([name, typ, record["intact"][typ]["falseCut"]])
    if second["local"]["edited"]["won"] == 0:
        reasons.append("Second pass withholds both local steps")
    reasons.append("A new independently surveyed cohort is required before adoption")
    return dict(
        decision="hold",
        reasons=reasons,
        translations=moves,
        rows=angles,
        files={
            str(p): digest(p)
            for p in [
                Path(__file__),
                judge.REPORT,
                extra.REPORT,
                OUT / "registration.json",
                OUT / "dense.json",
                OUT / "reader.json",
                Path(__file__).with_name("register_eave_shadow_join.py"),
                Path(__file__).with_name("dense_eave_shadow_join.py"),
            ]
        },
    )


if __name__ == "__main__":
    save(OUT / "reader.json", blind())
    verdict = check()
    save(DECISION, verdict)
    print(verdict["decision"], verdict["reasons"])
    for group, r in verdict["translations"].items():
        print(group, r["worse"], r["metrics"]["move"])

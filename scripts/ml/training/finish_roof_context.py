"""Cross-check archived predictions, UI records, geometric diagnostics and protected local controls."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import Polygon

from . import assess_roof_context as assess
from . import predict_roof_context as p
from . import surfaces_roof_context as model
from .reserve_roof_context import OUT, SEAL, WORK, digest, read, seal, verify


def main():
    verify()
    for name in ["before", "after"]:
        if not read(WORK / (name + ".log"))["ok"]:
            raise ValueError(name)
    if read(p.LOCK)["files"] != p.bind():
        raise ValueError("archive changed")
    for f in (p.LOCK, assess.layer.FROZEN, model.META, p.train.RULES, p.guard.CHOICE):
        for k, x in read(f)["files"].items():
            if digest(k) != x:
                raise ValueError(k)
    records = read(assess.ITEMS)
    stats = read(assess.STATS)
    assert stats["items"] == digest(assess.ITEMS)
    diagnostics = read(OUT / "alignment-limits.json")
    assert diagnostics["items"] == digest(assess.ITEMS)
    assert len(records) == 236
    originals = Counter()
    high = []
    differences = []
    cuts = []
    assembly = [*read(p.DATA)["rows"], *read(p.train.DATA)["rows"], *read(assess.layer.EXTRA)]
    n = 0
    for z in assembly:
        for o in z["options"]:
            n += 1
            q = Polygon(*o["shape"])
            if (
                not np.isfinite(o["x"]).all()
                or not q.is_valid
                or q.is_empty
                or not np.isfinite(q.bounds).all()
            ):
                raise ValueError(z["id"])
    for z in records:
        v = z["values"]
        d = z["drawings"]
        if any(
            shape
            and (not Polygon(*shape).is_valid or not np.isfinite(Polygon(*shape).bounds).all())
            for shape in d.values()
        ):
            raise ValueError(z["id"])
        if z["group"] in ("edited", "accepted"):
            if d["before"] != d["primary"]:
                raise ValueError(z["id"])
            originals[z["group"]] += 1
        if z["group"] == "edited" and v["before"]["iou"] > 0.95 and v["before"]["maxM"] > 0.35:
            high.append(z["id"])
        if v["extent"]["changed"]:
            differences.append(z["id"])
        if v["extent"]["falseCut"]:
            cuts.append(z["id"])
    if originals != {"edited": 56, "accepted": 134}:
        raise ValueError(originals)
    assert len(read(OUT / "cover-review.json")["rows"]) == 30
    scripts = Path("scripts/ml/training")
    files = [
        Path("scripts/ml/roof_context.py"),
        Path("scripts/ml/tests/test_roof_context.py"),
        *scripts.glob("*_roof_context.*"),
        *[f for f in OUT.iterdir() if f.name != "decision.json" and not f.name.startswith(".")],
        WORK / "before.log",
        WORK / "after.log",
        WORK / "tests.log",
        WORK / "replay2.log",
        WORK / "items.json",
        assess.ITEMS,
        p.PRED,
        assess.layer.PRED,
        p.train.MODEL,
        model.MODEL,
        WORK / "mobile.png",
    ]
    decision = dict(
        parent=SEAL,
        run="roof-context",
        status="hold",
        release=False,
        active="Unmodified archived input",
        reason="No gains on the 56 local edits. Unchecked drafts introduce additions and cuts. All 11 extra cases still miss.",
        tested=len(records),
        hypotheses=n,
        finite=True,
        retained=originals,
        above95StillMissed=high,
        draftChanges=differences,
        draftCuts=cuts,
        remaining=diagnostics["summary"],
        next="Fit paired visible eaves and alternate stepped outlines by level. Compare against the 27 cases where all projected spans fail and a new spatial block.",
        files={str(k): digest(k) for k in sorted(files)},
    )
    if "--seal" in sys.argv:
        seal(OUT / "decision.json", decision)
    print(decision["retained"], len(high), n, len(differences), len(cuts))


if __name__ == "__main__":
    main()

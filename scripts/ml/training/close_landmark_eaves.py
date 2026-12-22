"""Certify a hold. Reference scores, manual photo reviews and inference remain separate."""

import json
from pathlib import Path

from .capture_landmark_eaves import LOCK
from .judge_landmark_eaves import OUT, WORK, check, digest, old, read, seal
from .pack_landmark_eaves import INDEX, PACK
from .predict_landmark_eaves import BIND
from .train_landmark_eaves import WEIGHT_FILE


def main():
    check()
    db = read(WORK / "dashboard.json")
    base = read(WORK.parent / "eave-pairs/joined.json")
    issues = {
        r["code"]
        for r in base["rows"]
        if r["kind"] == "local"
        and r["alignment"]["before"] is not None
        and r["alignment"]["before"] < 0.80
    }
    groups = {}
    for name, selected in [
        ("disputed", issues),
        ("weak", {r["code"] for r in db["rows"] if r.get("weak")}),
    ]:
        for end in ["", "_review"]:
            group = old.summary(
                [r["targets"][r["group"] + end] for r in db["rows"] if r["code"] in selected]
            )
            groups[name + end] = group
            if name == "disputed" and group["view"] != base["summary"][name + end]["view"]:
                raise ValueError(name + end)
    seal(OUT / "disagreements.json", groups)
    print(
        [
            (
                k,
                [
                    (m, v[m]["n"], v[m]["misses"], v[m]["falseAdd"], v[m]["iou"])
                    for m in ("view", "photo_fit")
                ],
            )
            for k, v in groups.items()
        ]
    )
    for f, k in read(INDEX)["files"].items():
        if digest(PACK / f) != k:
            raise ValueError(f)
    for f, k in read(BIND)["files"].items():
        if digest(f) != k:
            raise ValueError(f)
    if not all(
        json.loads((WORK / p).read_text().split("\n", 1)[-1])["ok"]
        for p in ("before.log", "after.log")
    ):
        raise ValueError("Guard")
    root = Path("scripts/ml")
    doc = OUT.parent / "2026-12-17-landmark-eaves.md"
    targets = [
        LOCK,
        doc,
        root / "landmark_eaves.py",
        root / "tests/test_landmark_eaves.py",
        *sorted((root / "training").glob("*_landmark_eaves.*")),
        WEIGHT_FILE,
        *sorted(PACK.rglob("*")),
        *sorted(WORK.glob("*.json")),
        *sorted((WORK / "features").glob("*.npz")),
        *sorted((WORK / "act").glob("*.png")),
        *sorted(OUT.iterdir()),
    ]
    seal(
        OUT / "decision.json",
        dict(
            parent=digest(LOCK),
            decision="Retain current automatic drawings. New fusion and position estimates are review only.",
            productionChanged=False,
            fieldworkChanged=False,
            encoderFrozen=True,
            training=dict(subjects=211, sides=1136, validation=115, photos=59, added=60),
            counts=dict(
                local=190,
                edits=56,
                controls=134,
                checks=17,
                scoredChecks=15,
                simulatedAndIntact=46,
                weak=33,
            ),
            files={
                str(f): digest(f) for f in targets if f.is_file() and f != OUT / "decision.json"
            },
        ),
    )


if __name__ == "__main__":
    main()

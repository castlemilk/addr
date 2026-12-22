"""Verify the frozen evidence, both scoring sets, fresh local inference and gallery."""

import json
from pathlib import Path

import cv2
from shapely import Polygon

from . import confirm_visible_eaves as confirm
from . import diagnose_visible_eaves as diagnosis
from . import freeze_visible_eaves as freeze
from . import gallery_visible_eaves as gallery
from . import judge_visible_eaves as judge
from . import returns_visible_eaves as steps
from . import score_visible_eaves as score
from .collect_eave_shadow_join import digest, read, save
from .reserve_visible_eaves import DECISION as PARENT
from .reserve_visible_eaves import OUT, WORK, check, previous

DECISION = OUT / "decision.json"


def verify():
    check()
    cv2.setNumThreads(1)
    if digest(previous.DECISION) != PARENT or read(freeze.LOCK)["files"] != freeze.signature():
        raise ValueError("Parent mismatch")
    if read(steps.LOCK) != steps.inputs() or read(steps.REPORT)["lock"] != digest(steps.LOCK):
        raise ValueError("Changed shape hypotheses")
    if confirm.fit.seal.roster() != read(confirm.fit.seal.LOCK):
        raise ValueError("Audit sample changed")
    if read(confirm.LOCK) != confirm.files():
        raise ValueError("Corner outputs changed")
    for file in ("baseline.log", "guard-after.log"):
        text = (WORK / file).read_text()
        if not json.loads(text[text.index("{") :])["ok"]:
            raise ValueError(file)
    for mod, path in [(judge, judge.DETAIL), (score, score.SCORES)]:
        rows, bad = mod.evaluate()
        if read(path) != json.loads(json.dumps(rows)) or mod.report(rows, bad) != read(
            mod.REPORT
        ):
            raise ValueError("Scores differ " + str(path))
    print("Reproduced both score joins")
    if gallery.build() != (OUT / "index.html").read_text() or diagnosis.classify() != read(
        diagnosis.DIAG
    ):
        raise ValueError("Review differs")
    model = confirm.load()
    p = read(confirm.PRED)["local"]
    for a, b in zip(confirm.local(model), p, strict=True):
        if (
            a["code"] != b["code"]
            or a["reason"] != b["reason"]
            or not Polygon(*a["shapes"]["after"]).equals(Polygon(*b["shapes"]["after"]))
        ):
            raise ValueError("Drift at " + a["code"])
    print(len(p), "local predictions reproduced")
    local = list(freeze.parent.local_inputs())
    drafts = read(steps.PRED)["local"]
    old = read(freeze.PRED)["local"]
    check_wide = []
    for r, m, d in zip(local, old, drafts, strict=True):
        if m["review"]["view"] != "fitted extension":
            continue
        near = list(freeze.neighbours(r, local))
        attempt = model.review(
            r["p"],
            Polygon(*m["full"]["before"]),
            r["rgb"],
            r["g"],
            frame=r["frame"],
            neighbours=near,
        )
        alt, _ = steps.returns.paired(attempt.wide, r["rgb"], r["g"], model.pixels, near)
        if not alt.equals_exact(
            Polygon(*d["shapes"]["steps"]), 1e-6
        ) or not attempt.wide.equals_exact(Polygon(*m["full"]["wide"]), 1e-6):
            raise ValueError("Wider view drift")
        check_wide.append(r["code"])
    include = [
        Path(__file__),
        Path(diagnosis.__file__),
        Path(gallery.__file__),
        Path(gallery.__file__).with_name("show_visible_eaves.html"),
        freeze.LOCK,
        judge.REPORT,
        confirm.LOCK,
        score.REPORT,
        steps.LOCK,
        steps.REPORT,
        diagnosis.DIAG,
        OUT / "index.html",
        OUT / "220.png",
        OUT / "223.png",
        OUT / "saved-220.png",
    ]
    return dict(
        parent=PARENT,
        localRerun=len(p),
        photoRerun=check_wide,
        decision="Keep the live parent. Evaluate the straight bridge as a candidate. Hold the corner and wider fits for review.",
        reason="One human miss resolved. False additions persist on damaged inputs and wider fits. Local replay is not independent confirmation.",
        files={str(p): digest(p) for p in include},
    )


if __name__ == "__main__":
    result = verify()
    if DECISION.exists():
        if read(DECISION) != result:
            raise ValueError("Previously signed decision differs")
    else:
        save(DECISION, result)
    print(digest(DECISION))

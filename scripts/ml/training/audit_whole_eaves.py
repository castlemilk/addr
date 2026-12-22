"""Rebuild the decision from signed inputs and verify that a clean inference reload agrees."""

import json
from pathlib import Path

from .. import roof_context_draft as context
from . import check_whole_eaves as rays
from . import judge_whole_eaves as first
from . import reserve_whole_eaves as split
from . import review_whole_eaves as wide
from . import stress_whole_eaves as guard
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_whole_eaves import OUT, WORK

DECISION = OUT / "decision.json"


def verify():
    split.verify()
    if digest(split.prior.DECISION) != split.PARENT or split.prior.verify() != read(
        split.prior.DECISION
    ):
        raise ValueError("Parent changed")
    freeze = first.frozen
    freeze.route.check("route.json")
    if (
        freeze.signature() != read(freeze.LOCK)["files"]
        or wide.run.signature() != read(wide.run.LOCK)["files"]
        or rays.run.signature() != read(rays.run.LOCK)["files"]
        or guard.lock() != read(guard.LOCK)
    ):
        raise ValueError("Prediction or scoring code changed")
    for review, lock in [(first, freeze.LOCK), (wide, wide.run.LOCK), (rays, rays.run.LOCK)]:
        data = read(review.REPORT)
        if data["lock"] != digest(lock) or digest(review.DETAIL) != data.get(
            "details", data.get("scores")
        ):
            raise ValueError(review.REPORT)
    if read(guard.REPORT)["lock"] != digest(guard.LOCK) or read(first.REPORT)["blind"] != digest(
        WORK / "blind.json"
    ):
        raise ValueError("Review mismatch")
    parts = [
        set(read(split.SPLIT)["groups"]["evaluation"]["indices"]),
        set(read(wide.run.PLAN)["indices"]),
        set(read(rays.run.PLAN)["indices"]),
    ]
    if len(set.union(*parts)) != sum(map(len, parts)) or sum(map(len, parts)) != 2948:
        raise ValueError("Overlapping groups")
    numbers = {z["code"]: z["number"] for z in read(archive.PRIOR / "extent.json")["audit"]}
    cohorts = read(first.DETAIL)
    net = freeze.route.load()
    checks = []
    planned = []
    drafts = read(guard.DATA)["local"]
    for src, row in zip(freeze.local_inputs(), drafts, strict=True):
        n = numbers[src["code"]]
        if src["code"] != row["code"]:
            raise ValueError("Wrong row")
        p = src["p"]
        q = freeze.poly(row["shapes"]["protected"])
        if not p.equals(freeze.poly(row["shapes"]["before"])) or (p - q).area > 1e-7:
            raise ValueError("Base changed")
        if not p.equals(q):
            planned.append(n)
        if n in (212, 213, 220, 221, 223, 227, 238, 312):
            proposal = context.predict(net, p, src["frame"], src["rgb"], src["g"])
            if (proposal.wider ^ q).area > 1e-6:
                raise ValueError("Reload mismatch")
            checks.append(n)
    if sorted(planned) != [220, 223] or len(checks) != 8:
        raise ValueError("Unexpected proposal")
    photo = {z["number"]: z["values"] for z in read(rays.DETAIL)["photo"]}
    retained = {}
    rejected = []
    for k in ["edited", "accepted"]:
        before = read(first.REPORT)["metrics"][k]["before"]
        retained[k] = before
        for r in cohorts[k]:
            if r["values"]["trial"]["changed"]:
                rejected.append(r["number"])
    for p in [WORK / "guard.log", WORK / "guard-after.log"]:
        text = p.read_text()
        if not json.loads(text[text.index("{") :])["ok"]:
            raise ValueError(p)
    include = [
        Path(__file__),
        OUT / "index.html",
        OUT / "review-v2.json",
        OUT / "review.json",
        WORK / "blind.json",
        OUT / "fit.json",
        OUT / "route.json",
        first.REPORT,
        wide.REPORT,
        rays.REPORT,
        guard.REPORT,
        freeze.LOCK,
        wide.run.LOCK,
        rays.run.LOCK,
        guard.LOCK,
    ]
    return dict(
        parent=split.PARENT,
        decision="Retain the previous automatic geometry. Wider projections are review only.",
        files={str(p): digest(p) for p in include},
        retained=retained,
        reload=sorted(checks),
        rejectedTrial=sorted(rejected),
        localDrafts=[
            dict(number=n, before=photo[n]["before"]["iou"], wider=photo[n]["rays"]["iou"])
            for n in sorted(planned)
        ],
        rationale=[
            "Six false survey additions",
            "No demonstrated gain against the 56 local edits",
            "Sensitivity to corner noise",
        ],
        next="Learn reliable side directions from the uncut spans and keep clear setbacks as hard negatives. Use new roofs, separate levels and full-width references.",
    )


if __name__ == "__main__":
    save(DECISION, verify())
    print(digest(DECISION))

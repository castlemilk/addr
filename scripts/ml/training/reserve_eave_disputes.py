"""Blind stress packet selected by the archived decision only, before new judgments."""

import hashlib
import shutil

from .reserve_eave_evidence import CACHE, OUT, audit, read, save


def select():
    blocked = {a["uid"] for a in read(audit.OUT / "visual-checks.json")}
    src = read(audit.OUT / "checks.json")
    first = {}
    for a in src:
        first.setdefault(a["uid"], a)
    left = dict(edge_fit=12, offset=4)
    picks = []
    for uid in sorted(first, key=lambda x: hashlib.sha256(("edge-audit:" + x).encode()).digest()):
        row = first[uid]
        status = row["input"]["status"]
        if (
            uid in blocked
            or row["upper"]
            or len(row["input"]["edges"]) != 4
            or not left.get(status, 0)
        ):
            continue
        if row["input"] != row["views"]["combined"]:
            continue
        code = f"H{len(picks) + 1:02d}"
        left[status] -= 1
        picks.append(
            dict(
                code=code,
                uid=uid,
                sha=row["sha"],
                tile=row["tile"],
                site=row["site"],
                status=status,
            )
        )
    if any(left.values()):
        raise ValueError(left)
    return picks


def build():
    if (OUT / "locked.json").exists():
        raise ValueError("Already sealed")
    d = CACHE / "stress"
    d.mkdir(parents=True, exist_ok=True)
    picks = select()
    save(OUT / "disputes.json", picks)
    for row in picks:
        shutil.copyfile(
            audit.frozen.data.CHIPS / (row["uid"] + ".png"), d / (row["code"] + ".png")
        )
    print("Blind challenge packed", len(picks))


if __name__ == "__main__":
    build()

"""Reserve building-disjoint, cached Vicmap captures. No test geometry is read into the model."""

from pathlib import Path

from shapely import box

from . import data_level_contours as parent
from . import sam_corner_anchors as sam
from .reserve_level_contours import FIXED, OLD, digest, read, seal

BASE = Path("docs/roof-model-loops/level-contours")
OUT = BASE.parent / "roof-context"
WORK = Path(".run/roof-model-loop/roof-context")
PARENT = BASE / "decision.json"
PREVIOUS = WORK.parent / "level-contours"
FRAMES = Path("docs/mooroolbark-residential/roof-redraw/frames.json")
SPLIT = OUT / "split.json"
ROOT = Path("data/training/roof-surfaces/20261222-roof-context")
SEAL = "0e2a7df96f005cfdcd845b4be48a92f43c4f466ce95c1b7157106535ceb70f18"


def verify():
    if digest(PARENT) != SEAL:
        raise ValueError("Wrong parent")
    for k, v in read(PARENT)["files"].items():
        if not Path(k).exists() or digest(k) != v:
            raise ValueError(k)


def reserve():
    verify()
    sets = {}
    used = []
    for p in read(FIXED):
        x, y = p["origin"]
        used.append(box(x, y, x + p["w"], y + p["h"]))
    prior = read(OLD / "split.json")["rows"]
    for row in prior.values():
        used.append(box(*row["bounds"]))
    for row in read(BASE / "split.json")["rows"].values():
        used.append(box(*row["bounds"]))
    for role in ("train", "calibration"):
        entries = []
        for r in parent.development(role):
            b = prior[r["src"][6:]]["bounds"] if r["id"].startswith("prior-") else r["tileBounds"]
            if r["sha"] != digest(r["photo"]):
                raise ValueError(r["id"])
            entries.append(
                dict(id=r["id"], src=r["src"], photo=r["photo"], sha=r["sha"], g=r["g"], bounds=b)
            )
        sets[role] = entries
    sets["previous"] = [r for r in read(PREVIOUS / "catalog.json").values() if r["role"] == "check"]
    check = []
    for r in sorted(read(FRAMES)["cases"], key=lambda z: z["n"]):
        if (
            not 265 <= r["n"] <= 306
            or r["scope"] != "unlabelled-address"
            or r["split"] == "excluded-overlap"
        ):
            continue
        frame = r["context"]
        b = box(*frame["bounds"])
        if max(b.bounds[2] - b.bounds[0], b.bounds[3] - b.bounds[1]) > 1100 or any(
            b.intersects(w) for w in used
        ):
            continue
        path = Path(".run/roof-redraw/chips") / (str(r["n"]) + ".png")
        if digest(path) != frame["chipSha256"]:
            raise ValueError(path)
        used.append(b)
        check.append(
            dict(
                id=str(r["n"]),
                sha=frame["chipSha256"],
                bounds=frame["bounds"],
                g=r["g"],
                photo=str(path),
            )
        )
    sets["challenge"] = check
    for t in sets["train"]:
        for held in sets["previous"] + sets["calibration"] + sets["challenge"]:
            if t["sha"] == held["sha"] or box(*t["bounds"]).intersects(box(*held["bounds"])):
                raise ValueError(t["id"])
    print({k: len(v) for k, v in sets.items()})
    print([z["id"] for z in check])
    seal(
        SPLIT,
        dict(
            parent=SEAL,
            plan=digest(OUT / "plan.md"),
            frames=digest(FRAMES),
            groups=sets,
            encoder=sam.WEIGHT,
        ),
    )


if __name__ == "__main__":
    reserve()

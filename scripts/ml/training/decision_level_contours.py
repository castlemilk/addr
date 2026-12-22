"""Freeze inputs and refuse any release with a protected regression, including fewer but larger mistakes."""

from pathlib import Path

from shapely import box

from . import data_level_contours as data
from . import judge_level_contours as judge
from .reserve_level_contours import FIXED, LOCK, OLD, OUT, ROOT, WORK, digest, read, seal


def split():
    old = read(OLD / "split.json")["rows"]
    train = data.development("train")
    cal = data.development("calibration")
    check = read(OUT / "check-levels.json")["rows"]
    replay = read(FIXED)
    areas = []
    for r in replay:
        x, y = r["origin"]
        areas.append(box(x, y, x + r["w"], y + r["h"]))
    held = areas + [box(*r["tileBounds"]) for r in cal + check]
    for r in train:
        b = old[r["src"][6:]]["bounds"] if r["id"].startswith("prior-") else r["tileBounds"]
        if any(box(*b).intersection(t).area > 0 for t in held):
            raise ValueError("Overlapping training frame")
        if digest(r["photo"]) != r["sha"]:
            raise ValueError("Missing photo")
    if {r["sha"] for r in train} & {r["sha"] for r in cal + check + replay}:
        raise ValueError("Photo leak")
    return dict(
        train=len(train),
        calibration=len(cal),
        check=len(check),
        replay=len(replay),
        buildImages=len({r["sha"] for r in train}),
        pixelOverlaps=0,
    )


def reasons(scores, method):
    out = []
    for name in ("edited", "accepted", "intact", "primary", "damaged"):
        r = scores[name][method]
        before = scores[name]["before"]
        for k in ("falseAdd", "falseCut", "contacts", "lost"):
            if r[k] > before[k]:
                out.append([name, k, r[k]])
        if "fusion" in scores[name] and r["outsideM2"] > scores[name]["fusion"]["outsideM2"]:
            out.append([name, "larger excess area than previous proposal", r["outsideM2"]])
        if r["iou"] < before["iou"]:
            out.append([name, "overlap loss", r["iou"]])
        if name in ("accepted", "intact") and r["changed"]:
            out.append([name, "disturbed", r["changed"]])
        if name == "edited" and r["misses"] >= before["misses"]:
            out.append([name, "no net recovery", r["misses"]])
    return out


def main():
    judge.check()
    summary = read(judge.SCORES)
    scores = summary["scores"]
    if not all(read(WORK / name)["ok"] for name in ("before.log", "after.log")):
        raise ValueError("Guard failed")
    if digest(judge.ITEMS) != summary["items"]:
        raise ValueError("Item scores")
    issues = {name: reasons(scores, name) for name in ["checked", "corner"]}
    if any(not z for z in issues.values()):
        raise ValueError("Manual decision required")
    root = Path("scripts/ml")
    manifest = [
        LOCK,
        FIXED,
        root / "level_contours.py",
        root / "tests/test_level_contours.py",
        *sorted((root / "training").glob("*_level_contours.*")),
        ROOT / "development.json",
        ROOT / "levels.pkl",
        ROOT / "corner.pkl",
        *sorted((ROOT / "chips").glob("*.png")),
        *sorted((WORK / "sam").glob("*.npz")),
    ]
    manifest += [f for f in sorted(OUT.iterdir()) if f.is_file() and f.name != "decision.json"]
    for k in [
        "predictions-lock.json",
        "corner-lock.json",
        "hold-lock.json",
        "fit.json",
        "corner-fit.json",
    ]:
        manifest.extend(Path(f) for f in read(OUT / k)["files"])
    manifest.extend(
        [
            judge.ITEMS,
            WORK / "photo-scores.json",
            WORK / "chips.json",
            WORK / "before.log",
            WORK / "after.log",
        ]
    )
    for key, value in read(OUT / "predictions-lock.json")["masks"].items():
        if digest(data.BASE / "sam" / (key + ".npz")) != value:
            raise ValueError("SAM mask drift")
    files = {
        str(f.resolve().relative_to(Path.cwd())) if f.is_absolute() else str(f): digest(f)
        for f in manifest
    }
    seal(
        OUT / "decision.json",
        dict(
            parent=digest(LOCK),
            decision="Hold both models. Retain the original outlines. Challenge registration and scope before fitting further corrections.",
            counts=split(),
            scores=scores,
            refusal=issues,
            files=files,
            training="Local level and corner classifiers. No SAM updates.",
            encoderFrozen=True,
            fieldworkChanged=False,
            productionChanged=False,
        ),
    )
    print(len(files), "file digests. No release.")


if __name__ == "__main__":
    main()

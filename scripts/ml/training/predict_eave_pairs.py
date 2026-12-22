"""Separate drawing coordinates from a display-only image correction. Lock ungraded proposals."""

from pathlib import Path
from unittest.mock import patch

import cv2
import torch

from .. import roof_atlas as coverage
from . import calibrate_eave_pairs as cal
from . import corner_eave_pairs as pivot
from . import judge_whole_eaves as grading
from . import predict_eave_observer as previous
from . import predict_roof_atlas as old
from . import solve_eave_pairs as s
from . import train_eave_pairs as fit
from .capture_eave_pairs import BASE, OUT, WORK, digest, read, verify

LOCK = OUT / "predictions-lock.json"
PRED = WORK / "predictions.json"
CAT = WORK / "catalog.json"
SELECTED = WORK / "selected.json"
io = previous.run.io


def bindings():
    verify()
    deps = {}
    for f in (fit.FIT, cal.RULES, pivot.RULES):
        deps.update(read(f)["files"])
        deps[str(f)] = digest(f)
    for tag in fit.TAGS:
        deps[str(fit.MODELS / (tag + ".pt"))] = read(fit.FIT)["arms"][tag]["sha"]
    for file, h in deps.items():
        if digest(file) != h:
            raise ValueError(file)
    paths = [
        Path(__file__),
        Path(grading.__file__),
        Path(grading.scoring.__file__),
        Path(coverage.__file__),
        BASE,
        SELECTED,
        CAT,
        old.PRED,
        old.LOCK,
        Path(__file__).with_name("prepare_eave_pairs.cjs"),
        Path(__file__).with_name("capture_eave_pairs.py"),
    ]
    for r in read(CAT).values():
        paths.extend([r["photo"], WORK / "features" / (r["sha"] + ".npz")])
    return deps | {str(p): digest(p) for p in paths}


def records():
    for entry in previous.BASE.local():
        yield entry, False
    for entry in pivot.samples("check"):
        yield entry, False
    for entry in previous.transfer():
        yield entry, False
    for root, catalog, index, new in [
        (old.WORK, old.CAT, old.SELECTED, False),
        (WORK, CAT, SELECTED, True),
    ]:
        with (
            patch.object(previous.fit, "WORK", root),
            patch.object(previous.fit, "CAT", catalog),
            patch.object(previous, "SELECTED", index),
        ):
            for entry in previous.transfer():
                yield entry, new


def project(engine, raw, policy, margin, item, fresh):
    key, kind, img, roof, g, sha, _ = item
    size = img.shape[1::-1]
    logits = engine.score(img, roof, g, sha)
    # Keep all experiments in input coordinates. Only archived local records have a separate photo frame.
    registration = s.align(roof, g, logits["joint"])
    motion = registration["motion"] if registration and kind == "local" else [0.0, 0.0]
    options = {}
    for name, tag, xy, gate in [
        ("native", "joint", [0, 0], margin["joint"]),
        ("parallel", "joint", motion, cal.NO_TILT),
        ("joint", "joint", motion, margin["joint"]),
        ("colour", "colour", motion, margin["colour"]),
    ]:
        options[name] = s.propose(roof, g, logits[tag], xy, gate)
    drawn = {"before": roof}
    status = {}
    for name, proposals in options.items():
        drawn[name], status[name] = s.fit(roof, g, size, proposals, 0)
    drawn["gated"], status["gated"] = s.fit(roof, g, size, options["joint"], policy["broad"])
    corners = pivot.choices(roof, g, logits, motion) if kind != "local" or registration else []
    drawn["corner"], status["corner"] = pivot.apply(roof, g, size, corners, policy["corner"])
    drawn["final"] = drawn["corner"] if status["corner"] == "fitted" else drawn["gated"]
    status["final"] = "corner" if status["corner"] == "fitted" else status["gated"]
    # Display and direct-photo comparisons use the photo projection only.
    drawn["registered"] = s.translate_view(roof, motion, g)
    drawn["view"] = s.translate_view(drawn["joint"], motion, g)
    drawn["corner_view"] = s.translate_view(drawn["final"], motion, g)
    pairs, _ = raw.infer(img, roof, g, sha)
    drawn["atlas"] = previous.run.apply(roof, size, g, pairs["sam"], 0)
    drawn["old_auto"] = previous.run.apply(roof, size, g, pairs["sam"], policy["atlas"])
    return dict(
        code=key,
        kind=kind,
        sha=sha,
        g=g,
        fresh=fresh,
        size=size,
        motion=motion,
        registration=registration,
        options=options,
        status=status,
        corners=corners,
        drawings={k: io.dump(q) for k, q in drawn.items()},
    )


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    files = bindings()
    rules = read(cal.RULES)
    policy = dict(
        broad=rules["policy"]["chosen"]["floor"],
        corner=read(pivot.RULES)["chosen"]["floor"],
        atlas=read(old.RULES)["sam"]["chosen"]["floor"],
    )
    margin = {tag: info["chosen"]["floor"] for tag, info in rules["tilt"].items()}
    engine = cal.Engine()
    raw = old.Engine()
    parent = {(r["code"], r["kind"]): r for r in read(old.PRED)}
    rows = []
    for item, new in records():
        # Test answers from the synthetic data generator never enter inference.
        result = project(engine, raw, policy, margin, (*item[:6], None), new)
        if not new and not result["kind"].startswith("angle_"):
            prev = parent.pop((result["code"], result["kind"]))
            if prev["sha"] != result["sha"]:
                raise ValueError("Image drift")
            for k, q in [("before", "before"), ("sam", "atlas"), ("sam_auto", "old_auto")]:
                if not io.poly(prev["drawings"][k]).equals_exact(
                    io.poly(result["drawings"][q]), 1.0e-6
                ):
                    raise ValueError("Parent parity " + str(result["code"]))
        rows.append(result)
    if (
        len({(r["code"], r["kind"]) for r in rows}) != len(rows)
        or parent
        or sum(t["fresh"] for t in rows) != 27
        or bindings() != files
    ):
        raise ValueError("Roster or binding mismatch")
    fit.seal(PRED, rows)
    fit.seal(
        LOCK,
        dict(files=files, predictions=digest(PRED), policy=policy, margins=margin, count=len(rows)),
    )
    print("Predictions sealed", len(rows))


if __name__ == "__main__":
    main()

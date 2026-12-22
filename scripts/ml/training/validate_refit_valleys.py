"""Freeze the eave-agreement decision separately, then measure its effect on complete drawings."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .. import stepped_roof, stepped_valley_check
from .score_stepped_roofs import drawn, fingerprints, shell, stats
from .small_eave_returns import digest, read, write
from .stepped_roof_samples import REPORT, WORK


def code():
    return {
        "consensus": digest(Path(stepped_valley_check.__file__)),
        "candidate": digest(Path(stepped_roof.__file__)),
        "weights": digest(stepped_roof.WEIGHTS),
        "card": digest(stepped_roof.WEIGHTS.with_suffix(".json")),
    }


def freeze(split):
    assert read(REPORT / "valley-check-freeze.json") == code()
    folder = WORK / split
    before = read(REPORT / (split + "-before-seal.json"))
    after = read(REPORT / (split + "-after-seal.json"))
    assert {k: after[k] for k in fingerprints(split)} == fingerprints(split)
    metadata = read(folder / "views.json")
    frozen = {}
    for row in read(folder / "inputs.json"):
        uid = row["id"]
        dest = folder / "predictions"
        b = dest / (uid + "-before.json")
        a = dest / (uid + "-after.json")
        assert before["drawings"][uid] == digest(b) and after["drawings"][uid] == digest(a)
        incumbent = read(b)
        revised = read(a)
        paths = revised["valleys"]
        if paths and not shell(incumbent).equals_exact(shell(revised), 1e-5):
            parent = read(dest / (uid + "-parent.json"))
            im = Image.open(folder / (uid + ".png")).convert("RGB")
            paired = []
            if metadata[uid]["accepted"]:
                file = folder / (uid + "-paired.png")
                assert digest(file) == metadata[uid]["sha256"]
                paired = [Image.open(file).convert("RGB")]
            # Some parent paths can be compound. A compound span is retained as a unit.
            straight = [i for i, line in enumerate(paths) if len(line) == 2]
            probs = np.array([(0.0, 1.0)] * len(paths))
            probs[straight] = stepped_roof.seam_scores(
                im,
                shell(revised),
                row["g"],
                np.array([paths[i] for i in straight]).reshape(-1, 2, 2) * 2,
                views=paired,
            )
            keep = stepped_valley_check.accepted(drawn(parent), paths, probs, 2 * row["g"])
            paths = [p for i, p in enumerate(paths) if i in keep]
        frozen[uid] = paths
    write(folder / "checked-valleys.json", frozen)
    write(
        REPORT / (split + "-valley-check-seal.json"),
        {**code(), "drawings": digest(folder / "checked-valleys.json")},
    )


def grade(split):
    folder = WORK / split
    assert read(REPORT / (split + "-valley-check-seal.json")) == {
        **code(),
        "drawings": digest(folder / "checked-valleys.json"),
    }
    frozen = read(folder / "checked-valleys.json")
    inputs = read(folder / "inputs.json")
    answers = read(folder / "answers.json")
    result = {r["id"]: stats(answers[r["id"]]["valleys"], frozen[r["id"]], r["g"]) for r in inputs}
    write(REPORT / (split + "-checked-valleys.json"), result)
    print(
        split,
        {k: round(sum(v[k] for v in result.values()), 3) for k in next(iter(result.values()))},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("validation", "test", "junctions", "confirmation"))
    p.add_argument("mode", choices=("freeze", "grade"))
    args = p.parse_args()
    (freeze if args.mode == "freeze" else grade)(args.split)

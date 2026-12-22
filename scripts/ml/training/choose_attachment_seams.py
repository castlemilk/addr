"""Pick the rule before opening the new evaluation labels."""

from itertools import product
from pathlib import Path

from .calibrate_attachment_seams import CACHE, OUT, detector, digest, read, write


def compare(rows, rule):
    pick = []
    for item in rows:
        r = (
            item["baseline"]
            if not rule
            else detector.resolve(item["earlier"], item["baseline"], item["options"], rule)[0]
        )
        if r:
            pick.append((item["tile"], r["metric"]))
    return dict(
        policy=rule,
        correct=sum(m["recovered"] for t, m in pick),
        false=sum(m["false"] for t, m in pick),
        covered=sum(m["matchedM2"] for t, m in pick),
        outside=sum(m["excessM2"] for t, m in pick),
        tiles=len({t for t, m in pick if m["recovered"]}),
    )


def choose():
    if (OUT / "locked.json").exists():
        raise ValueError("Locked experiment")
    obs = read(CACHE / "calibration.json")
    assert obs["module"] == digest(Path(detector.__file__)) and obs["weights"] == digest(
        OUT / "seam.npz"
    )
    rows = obs["cases"]
    previous = compare(rows, None)
    grid = [
        compare(rows, dict(keep=k, inset=i, add=a))
        for k, i, a in product(
            (0.45, 0.50, 0.55, 0.60), (0.4, 0.45, 0.50, 0.55), (0.4, 0.45, 0.50, 0.55, 0.6)
        )
        if i <= k
    ]
    # Favour fewer false joins within the set of rules that at least preserve
    # coverage and reduce spurious area on the separate calibration sites.
    eligible = [
        r
        for r in grid
        if r["tiles"] >= 3
        and r["correct"] >= previous["correct"]
        and r["covered"] >= previous["covered"]
        and r["outside"] <= previous["outside"]
    ]

    def key(r):
        return (
            r["correct"] - 2 * r["false"],
            r["covered"] - r["outside"],
            -r["policy"]["inset"],
            -r["policy"]["keep"],
            r["policy"]["add"],
        )

    selected = max(eligible, key=key)
    broad = max(eligible, key=lambda r: (r["correct"], key(r)))
    cfg = dict(
        selected=selected,
        broad=broad,
        previous=previous,
        grid=grid,
        buildings=len(obs["buildings"]),
        weights=obs["weights"],
        versions=detector.versions(),
        calibration=digest(CACHE / "calibration.json"),
        code=digest(Path(__file__)),
    )
    write(OUT / "policy.json", cfg)
    print(previous, selected, broad, sep="\n")


if __name__ == "__main__":
    choose()

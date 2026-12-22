"""Post-review association of nested external masks. Never alters any footprint or internal sheet."""

from collections import Counter

from shapely import Polygon

from . import apply_surface_roles as fit
from . import audit_surface_roles as audit
from .reserve_surface_roles import OUT, ROOT, confirm, files, read, seal

LOCK = OUT / "grouping.json"
GROUPED = ROOT / "grouped.json"


def group(layers):
    # Keep the larger object and persist the child's index, so a valid
    # substructure can be recovered at review. Avoid transitive chaining.
    candidates = {
        i: Polygon(*t["shape"]) for i, t in enumerate(layers) if t["affiliation"] == "outside cover"
    }
    top = []
    sub = []
    for i in sorted(candidates, key=lambda n: (-candidates[n].area, n)):
        b = candidates[i]
        overlap, j = max((((b & candidates[a]).area / b.area, a) for a in top), default=(0.0, None))
        if overlap >= 0.9:
            sub.append(dict(mask=i, parent=j, portion=round(overlap, 6)))
        else:
            top.append(i)
    return dict(external=top, nested=sub)


def review():
    confirm(read(fit.LOCK)["files"])
    cases = read(fit.RESULT)
    rows = cases["local"] | {k: v["scoped"] for k, v in cases["archive"].items()}
    groups = {k: group(v["layers"]) for k, v in rows.items()}
    derived = {}
    for k, v in cases["local"].items():
        status = [o["mask"] for o in groups[k]["nested"]]
        derived[k] = dict(
            regions=v["layers"],
            grouping=groups[k],
            partition=v["surfaces"],
            photoOffsetM=v["alignment"]["shiftM"],
            map=v["final"],
            hiddenDuplicates=status,
            frame="Native photo for regions and partition. Original map for footprint.",
        )
    labels = read(audit.assessment.REF)["rows"]
    counts = Counter()
    examples = {}
    for r in labels:
        k = r["id"]
        g = groups[k]
        truth = [Polygon(pts) for pts in r["parts"][1:]]
        masks = [
            (j, Polygon(*o["shape"]))
            for j, o in enumerate(rows[k]["layers"])
            if o["affiliation"] == "attached" or j in g["external"]
        ]
        matches = audit.match(truth, masks)
        counts.update(
            matches=len(matches),
            unmatched=len(masks) - len(matches),
            misses=len(truth) - len(matches),
        )
        examples[k] = matches
    return derived, dict(
        groups=groups,
        levels=dict(counts),
        matches=examples,
        note="After visual inspection of H22c and H22d. No new evaluation. No footprint or partition changes.",
    )


def main():
    export, results = review()
    seal(GROUPED, export)
    seal(LOCK, dict(**results, files=files(__file__, fit.LOCK, audit.STATS, GROUPED)))
    print(
        results["levels"],
        "local children",
        sum(len(t["hiddenDuplicates"]) for t in export.values()),
    )


if __name__ == "__main__":
    main()

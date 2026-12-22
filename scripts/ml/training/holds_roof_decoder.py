"""Evidence-only notes for source records where one more eave would mislead the reviewer."""

import argparse
from pathlib import Path

from .capture_roof_decoder import digest
from .fieldwork_roof_decoder import (
    INDEX,
    OUT,
    PARENTS,
    assess,
    client,
    fetch,
    fw,
    human_state,
    read,
)
from .infer_roof_decoder import save

HOLD = OUT / "holds.json"
REASONS = {
    74: "The dark sail has inward-curving edges and exposed gaps to the pale sail and building. Review as fabric cover rather than a continuous eave.",
    75: "The white shade has four tensioned tips over open ground. Keep separate from the building and check the cover class.",
    77: "Bare trusses and the open floor remain visible across the western block. The adjacent white roofs do not establish a finished eave here.",
    178: "There are several separated blue portable-looking units. Check whether the middle unit is a permanent roof. Do not join across the aisles.",
    188: "The Vicmap image at 88A Brice shows earth, posts and stacked material on this site. A roof on another date is possible. Verify the image date before using this outline.",
    195: "The east construction frame has visible open trusses. Check the capture date before using a completed roof outline.",
    208: "The small pale patch between parking spaces and vegetation has irregular dark gaps. I cannot tell whether this is a solid cover. The large dark roof beside it is distinct.",
    209: "Curved fabric-like edges and open spaces are visible by the other shades. Check cover class and separate the sails.",
    212: "This window overlaps the tan roof in 213. I traced the complete connected level there. Check the tree-side join once for both windows. ",
}


def review(live=False):
    if HOLD.exists() or not live:
        return read(HOLD) if HOLD.exists() else REASONS
    api = client(writing=True)
    entries = {r["id"]: r for r in read(INDEX)}
    results = {}
    for n, reason in REASONS.items():
        row = entries[n]
        if (OUT / "fieldwork" / f"{n}.json").exists() or digest(Path(row["path"])) != row["sha"]:
            raise ValueError(n)
        if n == 212:
            reason += read(OUT / "fieldwork" / "213.json")["url"]
        prior = read(PARENTS / f"{n}.json")
        current = fetch(api, row["code"])
        if not fw._same(human_state(prior), human_state(current)):
            raise ValueError("Changed origin")
        note = "Vicmap visual review. " + reason + " Wider aerial SHA256 " + row["sha"] + "."
        new, uid = assess(api, current, note)
        if not fw._same(human_state(prior), human_state(new)):
            raise ValueError("Changed human decision")
        results[str(n)] = dict(
            reason=reason,
            agentReview=uid,
            photo=row["sha"],
            parent=row["code"],
            humanStateUnchanged=True,
            trainingEligible=False,
        )
    save(HOLD, results)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--publish", action="store_true")
    print(list(review(cli.parse_args().publish)))

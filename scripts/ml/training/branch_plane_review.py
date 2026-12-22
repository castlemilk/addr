"""Self-contained visual review of the same archived images as the scene route."""

import base64
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path

OUT = Path("docs/mooroolbark-residential/branch-planes")
WORK = Path(".run/branch-planes")
GREEN = "4fa078ff5ac6a8d4"

KEYS = (
    "ID_AD7E2AD5-",
    "ID_D8658248-",
    "ID_3A01B7A1-",
    "ID_ADB2ACE6-",
    "ID_28895B85-",
    "ID_A04126C4-",
    "ID_B2DEE8A1-",
    GREEN,
    "edit-" + GREEN,
)


def project(rows):
    """Apply the signed decision to a complete drawing, before grouping or scoring."""
    from .. import roof_checked_branches as guard
    from . import evaluate_branch_planes as study
    from .validate_valley_geographies import digest, read, write

    card = read(OUT / "guard.json")
    if (
        digest(Path(guard.__file__)) != card["source"]
        or guard.MINIMUM_SUPPORT != card["minimumSupport"]
        or digest(OUT / "comparison.json") != card["model"]
        or digest(OUT / "replication/sample.json") != card["replicationRoster"]
        or digest(OUT / "cases.jsonl.gz") != read(OUT / "comparison.json")["casesSha256"]
    ):
        raise ValueError("The checked release inputs changed")
    rejected = []
    for c in rows:
        change = c["info"].get("branch")
        if guard.accept(change):
            continue
        # The trial changed a single clipped line. Restore the full before-arm including faces.
        added = [v for v in c["after"]["lines"] if v["id"] in c["info"]["drawn"]]
        if len(added) != 1:
            raise ValueError("Unexpected clipped replacement")
        c.update(
            alternateLine=added[0],
            rejectedStop=True,
            changes=[],
            roleReviews={},
            recovered=[],
            lost=[],
            after=c["before"],
            withNomination=dict(score=c["before"]["score"]),
            fittedRing=c["beforeRing"],
        )
        c["info"] = {**c["info"], "branch": None, "drawn": {}, "review": {}, "fitted": []}
        if c.get("aligned"):
            c["aligned"]["after"] = c["aligned"]["before"]
        rejected.append(c["id"])

    def metrics(group):
        return dict(
            **study.old.old.old.old.old.old.aggregate(group),
            recovered=sum(len(c["recovered"]) for c in group),
            lost=sum(len(c["lost"]) for c in group),
        )

    sets = {k: [c for c in rows if c.get(k)] for k in ("prior400", "screen", "fresh", "balanced")}
    sets.update(
        {k: [c for c in rows if c["group"] == k] for k in ("signed-fold-test", "signed-original")}
    )
    sets["combined"] = sets["fresh"] + sets["balanced"]
    output = {k: metrics(group) for k, group in sets.items() if group}
    for k in ("fresh", "balanced", "combined"):
        for fam in ("pitched", "mixed", "low-slope", "unresolved", "other"):
            group = [c for c in sets[k] if (c["before"].get("family") or "other") == fam]
            if group:
                output[k + "-" + fam] = metrics(group)
    write(
        OUT / "checked.json",
        dict(groups=output, withheld=rejected, guard=digest(OUT / "guard.json")),
    )
    print("Restored", rejected)
    print("Combined", output["combined"])


def build():
    from .score_wider_valleys import write_register
    from .validate_valley_geographies import digest, read, write

    groups = {
        "balanced": WORK / "next",
        "fresh": WORK / "fresh",
        "screen": Path(".run/shadow-planes/confirmation"),
        "prior400": Path(".run/valley-release/check"),
    }
    by_id = {}
    for root in groups.values():
        if (root / "roster.json").exists():
            by_id.update(
                {
                    r["id"]: Path(r["image"]["path"])
                    for r in json.loads((root / "roster.json").read_bytes())
                }
            )
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        rows = list(map(json.loads, f))
    view = OUT / "review-data"
    view.mkdir(exist_ok=True)
    index = read(OUT / "fresh-index.json")
    trial = OUT / "replication"
    if (trial / "comparison.json").exists():
        if read(trial / "comparison.json")["casesSha256"] != digest(trial / "cases.jsonl.gz"):
            raise ValueError("Changed replication cases")
        with gzip.open(trial / "cases.jsonl.gz") as f:
            for c in map(json.loads, f):
                uid = c["id"]
                if uid in index:
                    raise ValueError("Duplicate fresh photo")
                index[uid] = dict(region=c["sourceTown"], sha=c["sha"], extra=True)
                pred = read(WORK / "next/checked" / (uid + ".json"))
                c.update(
                    balanced=True,
                    fresh=False,
                    screen=False,
                    confirmation=False,
                    prior400=False,
                    previous=False,
                    examples=False,
                    noPair=[],
                    newCandidates=[],
                    layout={},
                    boundary=pred["boundary"],
                    oldBoundary=pred["boundary"],
                    roleReviews=pred["info"]["review"],
                    fittedRing=pred["fittedRing"],
                    beforeRing=pred["beforeRing"],
                    withNomination=dict(score=c["after"]["score"]),
                    nomination=None,
                    crestPair=None,
                )
                rows.append(c)
    # Other models consume the frozen cases directly. Attach diagnostic alternatives only to the view.
    candidates = {}
    for folder in [OUT, trial]:
        if (folder / "relaxed.json").exists():
            file = folder / "shortlist.json"
            if digest(file) != read(folder / "relaxed.json")["sha256"]:
                raise ValueError("Changed alternatives")
            candidates.update(read(file))
    stages = {}
    if (OUT / "decisions.csv").exists():
        with (OUT / "decisions.csv").open() as stream:
            for r in csv.DictReader(stream):
                stages.setdefault(r["id"], []).append(
                    dict(
                        index=int(r["reference"]) - 1, stage=r["stage"], length=float(r["markedM"])
                    )
                )
    for c in rows:
        if c["id"] in candidates:
            c["alternateLine"] = candidates[c["id"]][0]
        if c["id"] in stages:
            c["checks"] = stages[c["id"]]
    project(rows)
    write(view / "fresh-index.json", index)
    (view / "cases.jsonl.gz").write_bytes(
        gzip.compress(
            "".join(
                json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows
            ).encode(),
            mtime=0,
        )
    )
    write_register(rows, destination=view, mode="branchplanes")
    with (OUT / "photo-offsets.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id",
                "sample",
                "photoRightM",
                "photoDownM",
                "edges",
                "stripsSupporting",
                "strips",
                "edgeResponseBefore",
                "edgeResponseAfter",
                "longLinesStronger",
                "longLinesChecked",
            ]
        )
        for case in rows:
            fit = case["info"].get("alignment")
            if not fit:
                continue
            sample = next(
                (k for k in ("prior400", "screen", "fresh", "balanced") if case.get(k)), "local"
            )
            sides = fit["interior"]
            writer.writerow(
                [
                    case["id"],
                    sample,
                    *[round(v, 3) for v in fit["metres"]],
                    fit["edges"],
                    fit["supported"],
                    fit["strips"],
                    fit["before"],
                    fit["after"],
                    sum(b > a for a, b in sides),
                    len(sides),
                ]
            )
    subset = [next(c for c in rows if c["id"].startswith(k)) for k in KEYS]
    selected = {c["id"] for c in subset}
    subset.extend(
        c
        for c in rows
        if c["id"] not in selected
        and (
            c["group"].startswith("signed")
            or c["changes"]
            or c.get("alternateLine")
            or c["noPair"]
            or (c["fresh"] and c["after"]["score"]["misses"])
        )
    )
    data = {}
    for q in subset:
        uid = q["id"]
        if uid.startswith("edit-"):
            path = Path("data/roof-surface-images") / q["sha"][:2] / (q["sha"] + ".png")
        elif q["group"] == "signed-fold-test":
            path = Path(".run/mooroolbark-vicmap-local/chips") / (uid + ".png")
        else:
            path = by_id[uid]
        body = path.read_bytes()
        if sha256(body).hexdigest() != q["sha"]:
            raise ValueError("Changed clip " + uid)
        data[uid] = "data:image/png;base64," + base64.b64encode(body).decode()

    def embed(obj):
        return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")

    html = (OUT.parent / "wider-valley-validation/review.html").read_text()
    marker = "const embedded = null;"
    if html.count(marker) != 1:
        raise ValueError("Review template changed")
    html = html.replace(
        marker,
        "const embedded = " + embed(dict(model="branchplanes", cases=subset, photos=data)) + ";",
    )
    (OUT / "review.html").write_text(html)


if __name__ == "__main__":
    build()

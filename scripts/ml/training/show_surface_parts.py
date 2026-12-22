"""Post-score comparison only. Keep survey-selected alternatives out of inference."""

import csv
import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon, from_wkt

from . import check_surface_parts as test
from .check_surface_parts import OUT, ROOT, bank, data, measure, read

ORDER = [
    "81B7588C",
    "435879F8",
    "39D2EB5D",
    "9C1DD875",
    "51904E4B",
    "1CD205A9",
    "0359DD26",
    "FB3B6EFD",
]


def records(group, trials):
    scores = read(bank.CACHE / (group + "-scored.json"))
    pred = read(OUT / (group + ".json"))
    prior = read(test.path(group))
    i = 0
    for j in bank.jobs(group):
        subset = scores[i : i + len(bank.load(j))]
        start = i
        i += len(subset)
        included = []
        for r in subset:
            gap = r["kind"] == "level" and not r["candidate"] and not r["before"]["recovered"]
            if (
                (group, r["index"]) in trials
                or r["before"] != r["after"]
                or r["question"]
                or gap
                and (group in test.REPLAY or group in test.TEST and r["viable"])
            ):
                included.append((r, gap))
        if not included:
            continue
        inputs, near, folder = data.inputs(j)
        parts = bank.load(j)
        targets = read(ROOT / (j[1] + "-labels.json"))
        for score, gap in included:
            index = score["index"]
            uid = score["uid"]
            pos = index - start
            a, raw, t = inputs[pos], parts[pos], targets[pos]
            if not uid == a["uid"] == raw["uid"] == t["uid"] or t["kind"] != score["kind"]:
                raise ValueError("Wrong building")
            p, ref = from_wkt(a["p"]), from_wkt(t["reference"])
            key = str(index)
            old = prior.get(key, {}).get("planes")
            entry = pred.get(key, {})
            addition = entry.get("draft")
            query = entry.get("query")
            options = raw["parts"]

            def polygon(d, p=p):
                return list(Polygon(d["outline"]).exterior.coords) if d else list(p.exterior.coords)

            audit = None
            distance = None
            crossing = None
            issue = None
            if gap and score["matches"] and not addition:

                def order(k, options=options, p=p, ref=ref):
                    q = options[k]
                    return q["clearance"] in ("clear", "remote"), measure(p, ref, q, data.G, [])[
                        "iou"
                    ]

                q = options[max(score["matches"], key=order)]
                audit = q["part"]
                issue = test.model.reason(q) or entry.get("deferred") or "rank"
                patch = Polygon(audit).difference(p)
                distance = min((patch.distance(n) * data.G for n in near[uid]), default=None)
                crossing = max(
                    (patch.intersection(n).area * data.G**2 for n in near[uid]), default=0
                )
            trial = trials.get((group, index))
            if trial:
                if (
                    trial["uid"] != uid
                    or addition
                    or trial["part"] != options[trial["position"]]["part"]
                ):
                    raise ValueError("Mismatched neighbour check")
                if audit is not None and trial["part"] != audit:
                    raise ValueError("Keep the alternative separate from the scored outline")
                audit = trial["part"]
                issue = "near another building"
                distance = trial["distance"]
                crossing = 0.0
            file = folder / (uid + ".png")
            with Image.open(file) as im:
                size = im.size
            if score["after"] != measure(p, ref, addition or old, data.G, near[uid]):
                raise ValueError("Changed scores")
            yield dict(
                id=uid[3:11],
                group=group,
                index=index,
                tile=j[1],
                path=os.path.relpath(file, OUT),
                size=size,
                before=score["before"],
                after=score["after"],
                original=polygon(old),
                revised=polygon(addition or old),
                ref=list(ref.exterior.coords),
                neighbours=[list(n.exterior.coords) for n in near[uid] if n.geom_type == "Polygon"],
                target=gap and group in test.REPLAY,
                independent=group in test.TEST,
                kind=score["kind"],
                matching=score["viable"],
                surfaces=score["surfaces"],
                changed=bool(addition),
                question=bool(query),
                blocked=score["viable"] and not score["clear"],
                issue=issue,
                distance=distance,
                crossing=crossing,
                audit=audit,
                trial=trial and trial["outcome"],
                query=query,
                decision=addition,
            )
    if i != len(scores):
        raise ValueError("Short review set")


def prepare():
    test.verify()
    analysis = read(OUT / "sensitivity.json")
    if analysis["stamp"] != test.digest(test.LOCK):
        raise ValueError("Stale neighbour check")
    trials = {(t["group"], t["index"]): t for t in analysis["examples"]}
    rows = [r for g in test.GROUPS for r in records(g, trials)]
    if sum(bool(r["trial"]) for r in rows) != len(trials):
        raise ValueError("Missing neighbour example")
    rows.sort(
        key=lambda r: ORDER.index(r["id"]) if r["id"] in ORDER else 20 if r["blocked"] else 30
    )
    result = read(OUT / "report.json")
    if result["stamp"] != test.digest(test.LOCK):
        raise ValueError("Old report")
    if sum(r["target"] for r in rows) != result["replay"]["missingCandidate"]["n"]:
        raise ValueError("Missing target cases")
    if (
        sum(r["independent"] and r["matching"] for r in rows)
        != result["unseen"]["missingCandidate"]["matching"]
    ):
        raise ValueError("Incomplete comparison")
    test.write(bank.CACHE / "viewer.json", rows)
    with (OUT / "boundaries.csv").open("w") as stream:
        fields = "id tile group index issue distance crossing".split()
        w = csv.writer(stream)
        w.writerow([*fields[:5], "nearestMappedMetres", "largestMappedOverlapM2"])
        for r in rows:
            if r["audit"]:
                w.writerow([r[k] for k in fields])
    return rows


def build():
    rows = read(bank.CACHE / "viewer.json")
    base = Path(__file__).parent
    style = (
        (base / "attachment_review.html")
        .read_text()
        .split("</style>")[0]
        .replace("Which roofs are attached?", "Lower roof review")
    )
    body = (
        (base / "surface_parts.html")
        .read_text()
        .replace("__ROWS__", json.dumps(rows, allow_nan=False))
        .replace("__STATS__", (OUT / "report.json").read_text())
    )
    (OUT / "index.html").write_text(style + body)


if __name__ == "__main__":
    prepare()
    build()

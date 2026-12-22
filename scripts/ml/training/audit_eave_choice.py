"""Explain the locked comparison and export a small review gallery after scoring."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from . import check_eave_choice as replay
from .check_eave_choice import OUT, WORK, archive, model, previous, read, stream, verify, write


def possible(r, z):
    """Diagnostic only. Which offered strips could achieve a local inward edit?"""
    roof = previous.footprint(r["eave"])
    g = r["metresPerPixel"]
    obs = model.inspect(previous.image(r), roof, g)
    if not obs:
        return 0, None
    sides, x, _ = obs
    scores = model.junctions.probability(x, model.junctions.model()[1])
    for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1):
        p = model.proposal(roof, g, sides, i)
        if not p:
            continue
        graded = replay.local_grade(r, z, dict(proposal=p, reason="audit", candidates=len(x)))
        if graded["outcome"] == "improved":
            return len(x), rank
    return len(x), None


def check_winner(row, label, earlier):
    """Measure the risk of overriding the decision for the ten lost improvements."""
    roof = previous.footprint(row["eave"])
    g = row["metresPerPixel"]
    bank, x, features = model.inspect(previous.image(row), roof, g)
    scores = model.junctions.probability(x, model.junctions.model()[1])
    i = int(scores.argmax())
    p = model.proposal(roof, g, bank, i)
    if not p:
        raise ValueError("Missing rank winner " + row["id"])
    lower = previous.footprint(p["lower"])
    original = previous.footprint(earlier["proposal"]["lower"])
    upper = previous.shape(label["levels"][0]["outline"])
    return dict(
        overlap_with_original=round(
            lower.intersection(original).area / lower.union(original).area, 5
        ),
        forced_loss_m2=round(lower.intersection(upper).area * g * g, 5),
        winner_depth_m=round(p["depthM"], 4),
        rank_score=round(float(scores[i]), 5),
        check_score=round(
            float(model.junctions.probability(features[i : i + 1], model.weights())[0]), 5
        ),
    )


def pct(item):
    if "after" in item:
        return round(100 * item["after"]["overlap"], 4)
    return None


def collect():
    verify(OUT / "lock.json", replay.LOCK)
    lock = read(OUT / "lock.json")
    groups = {**archive.checked_inputs(), **replay.test_inputs()}
    outputs = {**read(WORK / "archive.json"), **read(WORK / "test.json")}
    archive.check_predictions(archive.decisions(outputs), lock["decisions"])
    tables = replay.evaluate(groups, outputs)
    if replay.summaries(tables) != lock["summary"]:
        raise ValueError("Changed audit data")
    pools = replay.pools(tables)
    with (archive.OUT / "rank-audit.csv").open() as f:
        skipped = {
            r["roof"]: r["new_first_useful_rank"]
            for r in csv.DictReader(f)
            if r["cohort"] == "skipped" and r["outcome"] == "unchanged"
        }
    if len(skipped) != 35:
        raise ValueError("Previous misses changed")
    targets = {z["id"]: z for z in read(OUT / "local-labels.json")}
    for name, rows in groups.items():
        if name == "local":
            labels = targets
        elif name in ("test", "cities"):
            group = "fresh" if name == "test" else "cities"
            labels = {z["id"]: z for z in stream(OUT / (group + "-labels.jsonl.gz"))}
        else:
            labels = archive.references(name)
        for r in rows:
            uid = r["id"]
            a, b, c = tables[name][uid]
            prior, old, new = outputs[name][uid]
            key = uid[3:11] if name != "local" else uid
            group = None
            rank = skipped.get(uid)
            count = new["candidates"]
            if uid in skipped:
                group = "Ranked first" if uid in pools["ranked"] else "Other skips"
            elif uid in pools["lost"]:
                group = "Lost gains"
            elif uid in pools["edited"]:
                group = "Mooroolbark"
                if c["role"] == "separate":
                    count, rank = possible(r, targets[uid])
            elif uid in pools["fresh"]:
                if c["outcome"] in archive.BAD:
                    group = "False cuts"
                elif old["proposal"] != new["proposal"]:
                    group = "Fresh gains" if c["outcome"] == "improved" else "Needs review"
            elif key in ("07618F63", "E137A919", "ABEFE947"):
                group = "Earlier cuts"
            item = dict(
                set=name,
                roof=uid,
                group=group or c.get("group"),
                role=c["role"],
                dark=int(c["dark"]),
                status=c.get("status"),
                candidates=count,
                first_useful_rank=rank,
                original_pct=pct(a),
                before_pct=pct(b),
                after_pct=pct(c),
                before=b["outcome"],
                after=c["outcome"],
                previous_reason=b["reason"],
                reason=c["reason"],
            )
            example = None
            if group:
                label = labels[uid]
                truth = None
                if name == "local":
                    truth = dict(type="Polygon", coordinates=[label["ring"], *label["holes"]])
                elif c["role"] != "review":
                    truth = label["levels"][0]["outline"]

                def drawing(p, source=r):
                    return (
                        p["proposal"]["upper"]
                        if p["proposal"]
                        else p.get("baseline", source["eave"])
                    )

                example = dict(
                    key=key,
                    input=r,
                    ref=truth,
                    beforeShape=drawing(old),
                    afterShape=drawing(new),
                    original=drawing(prior),
                    audit=check_winner(r, label, prior) if group == "Lost gains" else None,
                )
            yield item, example


def export():
    rows = []
    gallery = []
    (OUT / "photos").mkdir(exist_ok=True)
    for item, ex in collect():
        rows.append(item)
        if not ex:
            continue
        r = ex["input"]
        path = Path(r["image"]["path"])
        dest = OUT / "photos" / path.name
        verify(path, r["image"]["sha256"])
        if not dest.exists():
            shutil.copyfile(path, dest)
        verify(dest, r["image"]["sha256"])
        r["image"]["path"] = str(dest)
        gallery.append({**item, **ex})
    with (OUT / "register.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(OUT / "portable.json", gallery)
    data = [
        dict(
            {k: v for k, v in ex.items() if k != "input"},
            photo=Path(ex["input"]["image"]["path"]).name,
        )
        for ex in gallery
    ]
    (OUT / "review-data.js").write_text(
        "const gallery = " + json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(len(rows), "rows,", len(gallery), "review cases")


if __name__ == "__main__":
    export()

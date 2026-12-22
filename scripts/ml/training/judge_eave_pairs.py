"""Do not alter a reference or pass it into inference. Compare native and archive geometry separately."""

import os
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from ..roof_atlas import covered
from . import corner_eave_pairs as pivot
from . import judge_eave_observer as earlier
from . import predict_eave_pairs as pred
from .capture_eave_pairs import BASE, OUT, WORK, digest, read
from .train_eave_observer import seal

DB = WORK / "dashboard.json"
SUMMARY = OUT / "comparison.json"
ARCHIVE = WORK.parent / "roof-atlas/dashboard.json"
BLIND = WORK / "blind.json"
RESULT = OUT / "assessment.json"


def grade(record, y):
    p = pred.io.poly(record["drawings"]["before"])
    values = {}
    for k, d in record["drawings"].items():
        q = pred.io.poly(d)
        measures = earlier.measure(p, q, y, record["g"])
        measures["coverage"] = round(covered(q, y, record["g"]), 7)
        values[k] = measures
    return dict(truth=pred.io.dump(y), perimeter=y.length * record["g"], values=values)


def summary(records):
    result = earlier.metrics(records)
    for tag, m in result.items():
        m["coverage"] = sum(t["perimeter"] * t["values"][tag]["coverage"] for t in records) / sum(
            t["perimeter"] for t in records
        )
        transitions = Counter(
            (t["values"]["atlas"]["maxM"] > 0.35, t["values"][tag]["maxM"] > 0.35) for t in records
        )
        m.update(vsAtlasRecovered=transitions[True, False], vsAtlasLost=transitions[False, True])
    return result


def main():
    lock = read(pred.LOCK)
    if digest(pred.PRED) != lock["predictions"] or pred.bindings() != lock["files"]:
        raise ValueError("Unsealed predictions")
    with (
        patch.object(earlier, "BLIND", BLIND),
        patch.object(earlier, "WORK", WORK),
        patch.object(earlier.p, "SELECTED", pred.SELECTED),
    ):
        labels = earlier.blind_targets()
    originals = {(r["kind"], r["code"]): r for r in read(ARCHIVE)["rows"]}
    fresh = {x["code"]: x for x in read(pred.SELECTED) if "code" in x}
    source_rows = {k: r for (t, k), r in originals.items() if t == "intact"}
    angles = {(t, k): y for k, t, _, _, _, _, y in pivot.samples("check") if t.startswith("angle_")}
    cohorts = defaultdict(list)
    results = []
    align = {r["source"]: r for r in read(OUT / "alignment.json")}
    for row in read(pred.PRED):
        k, t = row["code"], row["kind"]
        if row["fresh"]:
            y, label = labels.pop(k)
            source = fresh.pop(k)
            target = dict(new=grade(row, y)) if y is not None else {}
            row.update(
                title=k + " · Canberra",
                id=k,
                photo=os.path.relpath(source["file"], OUT),
                note=label["note"] + " " + label["uncertain"],
                confidence=label["confidence"],
                targets=target,
                group="new",
            )
        elif t.startswith("angle_"):
            ref = source_rows[k]
            row.update(
                title=k + " · " + t,
                id=k + "-" + t,
                photo=ref["photo"],
                note="Single angled corner. Synthetic check only.",
                targets=dict(angles=grade(row, angles.pop((t, k)))),
                group="angles",
            )
        else:
            r = originals.pop((t, k))
            m = r["review"]
            if r["sha"] != row["sha"]:
                raise ValueError("Wrong image")
            targets = {}
            for name, ref in m["targets"].items():
                v = grade(row, pred.io.poly(ref["truth"]))
                for old, new in [("sam", "atlas"), ("before", "before"), ("sam_auto", "old_auto")]:
                    for stat in ["iou", "falseAdd", "falseCut", "maxM", "missing", "extra"]:
                        if ref["values"][old][stat] != v["values"][new][stat]:
                            raise ValueError("Different scoring rule")
                targets[name] = v
            if t == "local":
                a = align.pop(k)
                row["alignment"] = a
                group = a["group"]
            elif t == "transfer":
                group = "fresh" if r["fresh"] else "blind"
            else:
                group = t
            idx = str(m["number"]) + ("" if t in ("local", "transfer") else "-" + t)
            row.update(
                title=idx + " · " + m["title"],
                id=idx,
                note=m["note"],
                confidence=m["confidence"],
                photo=r["photo"],
                link=m.get("link"),
                targets=targets,
                group=group,
            )
        if digest(OUT / row["photo"]) != row["sha"]:
            raise ValueError("Wrong source")
        for name, ref in row["targets"].items():
            cohorts[name].append(ref)
            if (
                row["kind"] == "local"
                and row["alignment"]["before"] is not None
                and row["alignment"]["before"] < 0.8
            ):
                if name == row["group"]:
                    cohorts["disputed"].append(ref)
                if name.endswith("_review"):
                    cohorts["disputed_review"].append(ref)
        results.append(row)
    if (
        labels
        or angles
        or originals
        or fresh
        or align
        or len(results) != lock["count"]
        or len({r["id"] for r in results}) != len(results)
    ):
        raise ValueError("Lost record")
    summary_data = {k: summary(t) for k, t in cohorts.items()}
    if [summary_data[g]["before"]["n"] for g in ["edited", "accepted", "disputed"]] != [
        56,
        134,
        114,
    ]:
        raise ValueError("Changed groups")
    seal(SUMMARY, summary_data)
    seal(DB, dict(rows=results, summary=summary_data, lock=digest(pred.LOCK)))
    seal(OUT / "blind.json", read(BLIND))
    files = [
        Path(__file__),
        Path(earlier.__file__),
        pred.LOCK,
        BLIND,
        OUT / "alignment.json",
        SUMMARY,
        ARCHIVE,
        DB,
        OUT / "blind.json",
        BASE,
    ]
    seal(RESULT, dict(files={str(f): digest(f) for f in files}))
    for k in ["edited", "accepted", "new", "disputed_review", "angles"]:
        v = summary_data[k]
        print(
            k,
            v["before"]["n"],
            [
                (tag, v[tag]["misses"], v[tag]["falseAdd"], round(v[tag]["iou"], 4))
                for tag in ("atlas", "native", "parallel", "joint", "final")
            ],
        )


if __name__ == "__main__":
    main()

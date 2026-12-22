"""Pair the sealed outputs with unmoved human marks and the corresponding clean surveys."""

from collections import Counter, defaultdict
from pathlib import Path

from shapely import Polygon

from . import confirm_visible_eaves as run
from . import judge_visible_eaves as first
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, WORK

SCORES = WORK / "corner-scores.json"
REPORT = OUT / "corners.json"


def evaluate():
    if read(run.LOCK) != run.files() or digest(first.DETAIL) != read(first.REPORT)["scores"]:
        raise ValueError("Unsealed")
    predictions = read(run.PRED)
    prev = read(first.DETAIL)
    local = {r["code"]: (k, r) for k in ("edited", "accepted") for r in prev[k]}
    result = defaultdict(list)
    for p in predictions["local"]:
        k, r = local[p["code"]]
        scored = first.base.score(p, Polygon(*r["truth"]), r["number"])
        if scored["values"]["before"] != r["values"]["before"]:
            raise ValueError("Local drift")
        result[k].append(dict(scored, reason=p["reason"]))
    data = {r["input"]["id"]: r["input"] for r in archive.data("audit")}
    used = set()
    for p in predictions["paired"]:
        x = data[p["code"]]
        pair = (p["code"], p["kind"])
        if pair in used or x["tile"] != p["tile"] or x["image"] != p["photo"]:
            raise ValueError("Wrong test pairing")
        used.add(pair)
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        scored = first.base.score(p, y)
        result[p["kind"]].append(dict(scored, reason=p["reason"], tile=p["tile"]))
    if (
        len(result["edited"]) != 56
        or len(result["accepted"]) != 134
        or len(result["intact"]) + len(predictions["invalid"]) != len(data)
    ):
        raise ValueError("Unaccounted record")
    return dict(result), predictions["invalid"]


def report(rows, invalid):
    return dict(
        files={str(p): digest(p) for p in [Path(__file__), run.LOCK, first.REPORT, SCORES]},
        metrics={k: first.base.metrics(v) for k, v in rows.items()},
        byTile={
            t: {
                k: first.base.metrics([x for x in rows[k] if x["tile"] == t])
                for k in ("intact", "side", "corner")
                if any(x["tile"] == t for x in rows[k])
            }
            for t in sorted({x["tile"] for x in rows["intact"]})
        },
        changed={
            k: [x["number"] for x in rows[k] if x["values"]["after"]["changed"]]
            for k in ("edited", "accepted")
        },
        reasons={k: dict(Counter(x["reason"] for x in v)) for k, v in rows.items()},
        excluded=invalid,
    )


def main():
    rows, invalid = evaluate()
    save(SCORES, rows)
    out = report(rows, invalid)
    save(REPORT, out)
    for k, b in out["metrics"].items():
        print(
            k,
            [
                (j, v["n"], v["misses"], v["falseAdd"], v["falseCut"], v["iou"], v["changed"])
                for j, v in b.items()
            ],
        )
    print(out["changed"], len(invalid))


if __name__ == "__main__":
    main()

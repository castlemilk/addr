"""Compare sealed predictions in a fixed native grid, separating new area from pre-existing error."""

from collections import defaultdict
from pathlib import Path

from shapely import Polygon

from . import freeze_visible_eaves as frozen
from . import judge_whole_eaves as base
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, WORK, check, noisy

REPORT = OUT / "comparison.json"
DETAIL = WORK / "scores.json"


def wide(row, y, n=None):
    result = base.score(dict(row, shapes=row["full"]), y, n)
    result["fitted"] = row["review"]["view"] == "fitted extension"
    return result


def evaluate():
    check()
    if read(frozen.LOCK)["files"] != frozen.signature():
        raise ValueError("Predictions changed")
    f = read(frozen.PRED)
    h = read(base.DETAIL)
    prev = {s["code"]: (k, s) for k in ("edited", "accepted") for s in h[k]}
    photos = {s["code"]: s for s in h["photo"]}
    rows = defaultdict(list)
    for row in f["local"]:
        code = row["code"]
        group, s = prev[code]
        n = s["number"]
        y = frozen.poly(s["truth"])
        res = base.score(row, y, n)
        if res["values"]["before"] != s["values"]["before"]:
            raise ValueError(f"Reference drift {n}")
        res["review"] = row["review"]
        rows[group].append(res)
        # Show what forcing a fitted shell back into the human-marked frame would do.
        if frozen.poly(row["full"]["before"]).equals(frozen.poly(row["shapes"]["before"])):
            rows[group + "Unrestricted"].append(wide(row, y, n))
        if code in photos:
            ref = photos[code]
            if ref["evidence"]["sha"] != row["photo"]["sha256"]:
                raise ValueError("Photo mismatch")
            rows["photo"].append(wide(row, frozen.poly(ref["truth"]), n))
    labels = {x["input"]["id"]: x["input"] for x in archive.data("confirmation")}
    excluded = []
    for row in f["pairs"]:
        if "skip" in row:
            excluded.append(row)
            continue
        x = labels[row["code"]]
        if x["image"] != row["photo"]:
            raise ValueError("Mismatched photo")
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        scored = base.score(row, y)
        rows[row["kind"]].append(scored)
        if row["kind"] == "damage" and scored["values"]["before"]["maxM"] > 0.35:
            rows["damagedOverLimit"].append(scored)
    refs = {
        r["code"]: frozen.poly(r["truth"]) for r in read(noisy.WORK / "rays-scores.json")["crop"]
    }
    for row in f["replay"]:
        scored = wide(row, refs[row["code"]])
        rows["noisy"].append(scored)
    for key in ["photo", "noisy"]:
        rows[key + "Routed"] = [r for r in rows[key] if r["fitted"]]
    if (
        [len(rows[k]) for k in ("edited", "accepted", "photo", "noisy")]
        != [56, 134, 24, len(read(noisy.DATA)["noisy"])]
        or len(rows["intact"]) + len(excluded) != len(labels)
        or len(rows["damage"]) + len(rows["unmodified"]) != len(rows["intact"])
    ):
        raise ValueError("Lost cases")
    return dict(rows), excluded


def report(rows, excluded):
    metrics = {key: base.metrics(batch) for key, batch in rows.items() if batch}
    return dict(
        lock=digest(frozen.LOCK),
        scores=digest(DETAIL),
        excluded=excluded,
        files={
            str(p): digest(p)
            for p in [
                base.DETAIL,
                noisy.WORK / "rays-scores.json",
                Path(__file__),
                Path(base.__file__),
                Path(base.scoring.__file__),
            ]
        },
        metrics=metrics,
    )


if __name__ == "__main__":
    rows, skips = evaluate()
    save(DETAIL, rows)
    out = report(rows, skips)
    save(REPORT, out)
    for k, res in out["metrics"].items():
        print(
            k,
            [
                (j, v["n"], v["misses"], v["falseAdd"], v["falseCut"], v["iou"], v["changed"])
                for j, v in res.items()
            ],
        )

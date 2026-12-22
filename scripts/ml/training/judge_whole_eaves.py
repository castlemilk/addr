"""Score final polygons on unchanged local edits. Keep independent evidence separate."""

from collections import defaultdict

from shapely import Polygon

from . import freeze_whole_eaves as frozen
from . import score_eave_routing as scoring
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_whole_eaves import OUT, WORK, prior, verify

REPORT = OUT / "comparison.json"
DETAIL = WORK / "results.json"


def measure(p, q, truth, g):
    if not q.is_valid or q.is_empty:
        raise ValueError("Bad geometry")
    out = scoring.grade(p, q, truth, g)
    cut = p - q
    out["falseCut"] = bool(
        cut.area * g * g > 0.01 and cut.intersection(truth).area > 0.35 * cut.area
    )
    out["changed"] = p.symmetric_difference(q).area * g * g > 0.01
    return out


def metrics(batch):
    result = scoring.summary(batch)
    for key, values in result.items():
        items = [v["values"][key] for v in batch]
        values.update(
            falseCut=sum(z["falseCut"] for z in items),
            changed=sum(z["changed"] for z in items),
            gained=sum(
                s["values"]["before"]["maxM"] > 0.35 >= m["maxM"]
                for s, m in zip(batch, items, strict=True)
            ),
            lost=sum(
                s["values"]["before"]["maxM"] <= 0.35 < m["maxM"]
                for s, m in zip(batch, items, strict=True)
            ),
            wins=sum(
                s["values"]["before"]["iou"] < m["iou"] for s, m in zip(batch, items, strict=True)
            ),
            worse=sum(
                s["values"]["before"]["iou"] > m["iou"] for s, m in zip(batch, items, strict=True)
            ),
        )
    return result


def score(row, y, number=None, blind=False):
    before = frozen.poly(row["shapes"]["before"])
    shapes = dict(before=row["shapes"]["before"], whole=row["whole"]) if blind else row["shapes"]
    return dict(
        code=row["code"],
        number=number,
        kind=row["kind"],
        truth=frozen.dump(y),
        values={k: measure(before, frozen.poly(q), y, row["g"]) for k, q in shapes.items()},
    )


def main():
    verify()
    frozen.route.check("fit.json")
    frozen.route.check("route.json")
    if read(frozen.LOCK)["files"] != frozen.signature():
        raise ValueError("Unlocked")
    rows = read(frozen.PRED)
    packets = {z["tag"]: z for z in read(WORK / "packet.json")}
    blind = read(WORK / "blind.json")
    if isinstance(blind, dict):
        blind = blind.get("rows", blind.get("observations", blind.get("cases")))
    photos = {packets[b["tag"]]["uid"]: b for b in blind}
    if len(photos) != 24:
        raise ValueError("Blind panel")
    numbers = {z["code"]: z["number"] for z in read(archive.PRIOR / "extent.json")["audit"]}
    local = {m["code"]: (y, m["group"]) for _, y, m in archive.prior.score.local_targets()}
    previous = {
        s["code"]: s["values"]["after"] for s in read(prior.WORK / "final-scores.json")["local"]
    }
    scores = defaultdict(list)
    for row in rows["local"]:
        k = row["code"]
        n = numbers[k]
        y, group = local[k]
        scored = score(row, y, n)
        if any(
            scored["values"]["before"][j] != previous[k][j]
            for j in ["iou", "maxM", "falseAdd", "falseCut", "missing", "extra"]
        ):
            raise ValueError("Baseline drift " + k)
        scores[group].append(scored)
        if n in photos:
            b = photos[n]
            if b["sha"] != row["photo"]["sha256"]:
                raise ValueError("Blind image mismatch")
            result = score(row, Polygon(b["ring"]), n, True)
            result["evidence"] = b
            result["source"] = row["source"]
            scores["photo"].append(result)
    data = old.source("holdout")
    wanted = [data[i] for i in verify()["evaluation"]["indices"]]
    for i, row in enumerate(rows["evaluation"]):
        truth = frozen.clean(wanted[i // 2])
        if row["code"] != truth["id"] or row["photo"] != truth["image"]:
            raise ValueError("Wrong pair")
        y = Polygon(truth["eave"]["ring"], truth["eave"]["holes"])
        scored = score(row, y)
        scores["intact" if i % 2 else "damage"].append(scored)
    if [len(scores[k]) for k in ("edited", "accepted", "damage", "intact", "photo")] != [
        56,
        134,
        960,
        960,
        24,
    ]:
        raise ValueError("Lost rows")
    save(DETAIL, scores)
    summary = {k: metrics(v) for k, v in scores.items()}
    for family in ("clip", "extra", "corner"):
        summary[family] = metrics([z for z in scores["damage"] if z["kind"] == family])
    summary["crop_review"] = metrics([z for z in scores["photo"] if z["source"] != "single view"])
    save(
        REPORT,
        dict(
            lock=digest(frozen.LOCK),
            details=digest(DETAIL),
            blind=digest(WORK / "blind.json"),
            metrics=summary,
        ),
    )
    for k, group in summary.items():
        print(
            k,
            [
                (mode, m["misses"], m["falseAdd"], m["falseCut"], m["iou"])
                for mode, m in group.items()
                if mode in ("before", "trial", "strict", "whole")
            ],
        )


if __name__ == "__main__":
    main()

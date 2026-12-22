"""Repeat the fixed decisions against earlier photo reviews. These AI readings are secondary only."""

from collections import defaultdict

from . import judge_level_contours as judge
from .reserve_level_contours import OUT, WORK, digest, read, seal


def main():
    judge.check()
    source = WORK.parent / "landmark-eaves/dashboard.json"
    fixed = {r["id"]: r for r in read(source)["rows"] if r["kind"] == "local"}
    out = defaultdict(list)
    alt = {}
    reports = {}
    for r in read(judge.ITEMS):
        if r["group"] not in ["edited", "accepted"]:
            continue
        a = fixed[r["id"]]
        key = a["group"] + "_review"
        if key not in a["targets"]:
            continue
        y = a["targets"][key]
        variants = {
            k: r["drawings"][k] for k in ("before", "joint", "fusion", "raw", "checked", "corner")
        }
        scores = judge.score(variants, y["truth"], r["g"], [])
        if any(scores["before"][f] != x for f, x in y["values"]["before"].items()):
            raise ValueError("Different baseline")
        out[key].append(dict(values=scores))
        alt[r["id"]] = scores
    for key in ("fusion", "raw", "checked", "corner"):
        flags = [
            r
            for r in read(judge.ITEMS)
            if r["group"] in ("edited", "accepted") and r["values"][key]["falseAdd"]
        ]
        both = [r["id"] for r in flags if r["id"] in alt]
        reports[key] = dict(
            flagged=len(flags),
            alsoReviewed=len(both),
            alsoFlagged=sum(alt[k][key]["falseAdd"] for k in both),
            reviewDisagreement=[k for k in both if not alt[k][key]["falseAdd"]],
        )
    summary = {k: judge.metrics(v) for k, v in out.items()}
    out_file = WORK / "photo-scores.json"
    seal(out_file, alt)
    seal(
        OUT / "photo.json",
        dict(
            source=digest(source),
            decisions=digest(judge.ITEMS),
            results=digest(out_file),
            scores=summary,
            flags=reports,
        ),
    )
    print(
        {
            k: [(n, s["misses"], s["falseAdd"], s["iou"]) for n, s in v.items()]
            for k, v in summary.items()
        }
    )
    print(reports)


if __name__ == "__main__":
    main()

"""Same metric and reference as the first trial. Keep the alternative AI traces separate."""

from collections import defaultdict

from shapely.geometry import shape

from . import infer_roof_decoder as base
from . import project_roof_decoder as run
from .infer_roof_decoder import digest, io, measure, read, save
from .judge_corner_anchors import DETAIL
from .judge_whole_eaves import metrics


def score():
    lock = read(run.LOCK)
    if lock["outputs"] != digest(run.PRED) or lock["files"] != run.hashes():
        raise ValueError("Unsealed run")
    earlier = {(r["kind"], r["code"]): r for r in read(base.PRED)}
    if digest(base.PRED) != read(base.LOCK)["outputs"]:
        raise ValueError("Unsealed prior")
    labels = read(base.fit.MARKS)["rows"]
    archived = {
        r["code"]: (k, r) for k, v in read(DETAIL).items() if k in ("edited", "accepted") for r in v
    }
    manual = {r["number"]: r for r in read(base.OUT / "traces.json")}
    cohorts = defaultdict(list)
    for row in read(run.PRED):
        k = row["code"]
        p = io.poly(row["drawings"]["before"])
        old = earlier.pop((row["kind"], k))
        if row["source"] != old["source"] or old["drawings"]["before"] != row["drawings"]["before"]:
            raise ValueError("Replay input drift")
        targets = {}
        if row["kind"] == "local":
            split, r = archived.pop(k)
            n = r["number"] or 0
            targets[split] = io.poly(r["truth"])
            trace = manual.pop(n)
            if trace["sha"] != row["source"] or trace["group"] != split:
                raise ValueError("Wrong source")
            if trace["values"]:
                targets[split + "_review"] = io.poly(trace["drawings"]["direct"])
        else:
            n = k
            if labels[k]["role"] != "check":
                raise ValueError("Split")
            targets[row["kind"]] = shape(labels[k]["full"])
        shapes = dict(row["drawings"], pyramid=old["drawings"]["pyramid"])
        for key, y in targets.items():
            values = {tag: measure(p, io.poly(q), y, row["g"]) for tag, q in shapes.items()}
            cohorts[key].append(dict(number=n, values=values))
    if archived or manual or earlier:
        raise ValueError("Pair missing")
    return cohorts, {k: metrics(v) for k, v in cohorts.items()}


if __name__ == "__main__":
    rows, data = score()
    for f, z in [(run.OUT / "comparison.json", data), (run.s.DIR / "scores.json", rows)]:
        if not f.exists():
            save(f, z)
        if read(f) != z:
            raise ValueError("Score differs")
    for k, x in data.items():
        print(k, [(t, v["misses"], v["falseAdd"], v["falseCut"], v["iou"]) for t, v in x.items()])

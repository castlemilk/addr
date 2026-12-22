"""Read archived targets only after the prediction digest has been signed."""

from collections import defaultdict

from shapely.geometry import shape

from . import infer_roof_decoder as run
from .capture_roof_decoder import OUT, WORK, digest, read
from .judge_corner_anchors import DETAIL, corners, count, summarize
from .judge_whole_eaves import measure
from .run_corner_anchors import io


def evaluate():
    if read(run.LOCK)["outputs"] != digest(run.PRED) or read(run.LOCK)["files"] != run.files():
        raise ValueError("Unlock")
    table = {
        r["code"]: (k, r) for k, v in read(DETAIL).items() if k in ["edited", "accepted"] for r in v
    }
    labels = read(run.fit.MARKS)["rows"]
    groups = defaultdict(list)
    for row in read(run.PRED):
        k = row["code"]
        if row["kind"] == "local":
            group, old = table.pop(k)
            y = io.poly(old["truth"])
            n = old["number"]
        else:
            group = row["kind"]
            label = labels[k]
            if label["role"] != "check" or label["sha"] != row["source"]:
                raise ValueError(k)
            y = shape(label["full"])
            n = k
        g = row["g"]
        values = {}
        p = io.poly(row["drawings"]["before"])
        for name, z in row["drawings"].items():
            q = io.poly(z)
            ref = (
                shape(label["primary"]) if row["kind"] != "local" and name.endswith("_main") else y
            )
            v = measure(p, q, ref, g)
            v.update(edges=count(q), lostCorners=corners.loss(p, q, ref, g)["lost"])
            values[name] = v
        if row["kind"] == "local" and values["before"]["iou"] != old["values"]["before"]["iou"]:
            raise ValueError(n)
        groups[group].append(dict(code=k, number=n, values=values))
    if table:
        raise ValueError("Missing")
    return groups, {k: summarize(v) for k, v in groups.items()}


if __name__ == "__main__":
    rows, stats = evaluate()
    for dest, value in [(WORK / "metrics.json", rows), (OUT / "comparison.json", stats)]:
        if not dest.exists():
            run.save(dest, value)
        if read(dest) != value:
            raise ValueError(dest)
    for k, v in stats.items():
        print(
            k,
            [
                (key, r["misses"], r["falseAdd"], r["falseCut"], r["iou"])
                for key, r in v.items()
                if not key.endswith("main")
            ],
        )

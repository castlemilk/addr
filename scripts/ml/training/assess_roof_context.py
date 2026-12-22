"""Score the second locked experiment, preserving archival labels and separate level readings."""

from collections import defaultdict

import numpy as np
from shapely import Polygon

from . import judge_roof_context as judge
from . import layer_roof_context as layer
from . import predict_roof_context as p
from .data_level_contours import dump
from .hold_roof_context import EXT
from .reserve_roof_context import OUT, WORK, digest, read, seal, verify

ITEMS = WORK / "review.json"
STATS = OUT / "layer-scores.json"
REFERENCE = OUT / "readings.json"
LABELS = OUT / "levels.json"


def labels():
    frames = {w["id"]: w for w in read(EXT)}
    data = []
    for k, c, n, r, parts in read(REFERENCE):
        f = frames.pop(k)
        if digest(f["photo"]) != f["sha"]:
            raise ValueError(k)
        offset = np.minimum(
            np.subtract(f["size"], 400), np.maximum(0, np.floor(np.subtract(f["point"], 199.5)))
        ).astype(int)

        def convert(points, offset=offset, k=k):
            q = Polygon(np.array(points) + offset)
            if not q.is_valid:
                raise ValueError(k)
            return dump(q)

        data.append(
            dict(
                id=k,
                photo=f["photo"],
                sha=f["sha"],
                bounds=f["bounds"],
                primary=convert(r) if r else None,
                covers=list(map(convert, parts)),
                confidence=c,
                note=n,
                trainingEligible=False,
            )
        )
    if frames:
        raise ValueError("missing readings")
    seal(
        LABELS,
        dict(
            reviewer="Assistant visual check. Original Vicmap with coordinates only, followed by overlay self-check. Historical archive replay. No heights or unit survey.",
            role="evaluation only",
            version=1,
            lock=digest(layer.FROZEN),
            rows=data,
        ),
    )
    return {z["id"]: z for z in data}


def main():
    verify()
    if p.bind() != read(p.LOCK)["files"]:
        raise ValueError("changed parent")
    for k, v in read(layer.FROZEN)["files"].items():
        if digest(k) != v:
            raise ValueError(k)
    refs = labels()
    entries = read(layer.PRED)
    first = {z["id"]: z for z in read(judge.ITEMS)}
    archive = {str(x["n"]): x for x in read(p.ARCHIVE)["cases"]}
    wins = {x["id"]: x for x in read(EXT) + read(p.WINDOWS)}
    catalog = {z["code"]: z for z in read(p.FIXED)}
    world = {
        z["code"]: Polygon(*z["drawings"]["before"]) for z in read(p.PREVIOUS / "items.json")[:190]
    }
    lookup = {z["id"]: z["code"] for z in read(p.PREVIOUS / "items.json")[:190]}
    groups = defaultdict(list)
    out = []
    for k, e in entries.items():
        shapes = e["drawings"]
        w = wins[k]
        others = []
        if k in first:
            a = first[k]
            y = a["truth"]
            alt = a["alt"]
            group = a["group"]
            if w["role"] == "local":
                code = lookup[k]
                others = list(judge.prior.pred.neighbours(world[code], code, world, catalog))
            if w["role"] == "previous":
                others = [
                    row["truth"]
                    for code, row in first.items()
                    if code != k and wins[code]["sha"] == w["sha"]
                ]
                others = [Polygon(*z) for z in others]
        else:
            raw = archive[k[1:]]
            ref = refs[k]
            if w["sha"] != raw["context"]["chipSha256"]:
                raise ValueError(k)
            y = judge.address(raw)
            alt = ref["primary"]
            group = "external"
            a = dict(
                id=k,
                title=k + " · " + raw["address"].title().replace(" Mooroolbark 3138", ""),
                truth=y,
                alt=alt,
                group=group,
                note=ref["note"],
                covers=ref["covers"],
                confidence=ref["confidence"],
            )
        scores = judge.grade(shapes, y, w["g"], others)
        if k in first and any(scores[q] != a["values"][q] for q in ("before", "after")):
            raise ValueError(k)
        groups[group].append(dict(values=scores))
        merged = dict(
            a,
            layerReason=e["reason"],
            surface=e["surface"],
            drawings={**a.get("drawings", {}), **shapes},
            values={**a.get("values", {}), **scores},
        )
        if alt:
            alternate = judge.grade(shapes, alt, w["g"], others)
            groups[group + "_alternate"].append(dict(values=alternate))
            merged["photoValues"] = {**a.get("photoValues", {}), **alternate}
        out.append(merged)
    stats = {k: judge.summarize(z) for k, z in groups.items()}
    seal(ITEMS, out)
    seal(
        STATS,
        dict(stats=stats, items=digest(ITEMS), lock=digest(layer.FROZEN), labels=digest(LABELS)),
    )
    for k in ["edited", "accepted", "previous", "challenge", "external", "external_alternate"]:
        print(
            k,
            [
                (name, m["misses"], m["falseAdd"], m["falseCut"], m["changed"], m["iou"])
                for name, m in stats[k].items()
            ],
        )


if __name__ == "__main__":
    main()

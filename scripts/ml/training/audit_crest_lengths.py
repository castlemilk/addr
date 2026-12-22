"""Measure signed overshoots and unsupported ridge length on the original photographs."""

from collections import defaultdict

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from . import evaluate_crest_junctions as last
from .valley_span_metrics import measure


def audit():
    last.frozen()
    sets, reg = last.inputs()
    extra = last.previous.survey_refs(reg)
    refs = (
        last.roofs.parent.roofs.parent.judge.references(
            [(k, r) for group in sets.values() for k, r in group if r["id"] not in extra]
        )
        | extra
    )
    sums = defaultdict(lambda: defaultdict(float))
    overs = []
    moves = []
    for d in last.old.corpus.records(last.OUT / "drawings.jsonl"):
        group = d["group"]
        uid = d["id"]
        g = d["g"]
        _, marks, complete = refs[uid]
        paths = last.test.geom.base.path
        map0, a = last.test.ridge_matches(d["before"], marks, g)
        map1, b = last.test.ridge_matches(d["after"], marks, g)
        if complete:
            truth = [(paths(m) * g).tolist() for m in marks if m["kind"] == "ridge"]
            for arm in ("before", "after"):
                pred = [(paths(m) * g).tolist() for m in d[arm] if m["kind"] == "ridge"]
                v = measure(truth, pred)
                sums[group][arm] += v["unsupportedM"]
        for idx in a.keys() & b.keys():
            for end in (0, 1):
                if a[idx][end] <= 0.5 < b[idx][end]:
                    oldslot = next(slot for slot, m in map0.items() if m == idx)
                    newslot = next(slot for slot, m in map1.items() if m == idx)
                    overs.append(
                        dict(
                            id=uid,
                            group=group,
                            mark=idx,
                            end=end,
                            survey=marks[idx]["points"],
                            beforeSlot=oldslot,
                            afterSlot=newslot,
                            beforeSignedM=float(a[idx][end]),
                            afterSignedM=float(b[idx][end]),
                        )
                    )
        for e in d["edits"]:
            if e["action"] != "place-end":
                continue
            i = e["inputSlot"]
            j = d["locations"][str(i)]
            moves.append(
                dict(
                    id=uid,
                    group=group,
                    inputSlot=i,
                    outputSlot=j,
                    end=e["end"],
                    changeM=e["signedMoveM"],
                    matchedBefore=map0.get(i),
                    matchedAfter=map1.get(j),
                    complete=complete,
                )
            )
    verified = 0
    for row in reg:
        with rasterio.open(row["sourcePath"]) as tif, Image.open(row["image"]["path"]) as cropped:
            rgb = np.moveaxis(tif.read((1, 2, 3), window=Window(*row["window"])), 0, 2)
            if not np.array_equal(rgb, np.asarray(cropped.convert("RGB"))):
                raise ValueError("Camera pixels changed in a new confirmation photo")
        verified += 1
    last.old.corpus.save(
        last.OUT / "length-audit.json",
        dict(
            nativePhotosVerifiedPixelForPixel=verified,
            unsupportedRidgeM=dict(sums),
            newOvershoots=overs,
            placedEnds=moves,
        ),
    )
    print(
        "Verified source pixels",
        verified,
        "New overshoots",
        [(r["group"], r["id"], round(r["afterSignedM"], 3)) for r in overs],
        flush=True,
    )


if __name__ == "__main__":
    audit()

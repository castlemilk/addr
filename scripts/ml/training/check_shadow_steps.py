"""Exploratory comparison on previously scored sets, including a genuine step control."""

from contextlib import contextmanager

import cv2
from shapely import from_wkt

from ..roof_shadow_step import simpler
from .freeze_wall_sections import (
    CHIPS,
    DEST,
    EVAL,
    OUT,
    G,
    collected,
    inputs,
    read,
    register,
    tables,
    write,
)
from .judge_wall_agreement import check, measure, more, targets


@contextmanager
def scope(g):
    if g == more.NAME:
        with more.active(), more.experiment.register():
            yield
    else:
        with register():
            yield


def score(g):
    choices = read(OUT / (g + "-changes.json"))
    ids = {int(i) for i, b in choices.items() if b["pick"]["source"] == "step"}
    if not ids:
        return
    data = list(targets(g))
    i = 0
    for job, (_, items, _, _) in zip(
        more.tasks() if g == more.NAME else tables(g), inputs(DEST / g), strict=True
    ):
        for k in sorted(ids):
            if i <= k < i + len(items):
                a = items[k - i]
                p = from_wkt(a["p"])
                truth, near = data[k]
                assert truth["uid"] == a["uid"]
                pick = choices[str(k)]["pick"]
                rgb = cv2.imread(str(CHIPS / (a["uid"] + ".png")))[:, :, ::-1].copy()
                candidate = simpler(p, rgb, G, collected(job)[k - i]["bank"], pick, near)
                ref = from_wkt(truth["reference"])
                yield dict(
                    group=g,
                    index=k,
                    uid=a["uid"],
                    candidate=candidate,
                    before=measure(p, ref, pick, G, near),
                    after=measure(p, ref, candidate or pick, G, near),
                )
        i += len(items)


if __name__ == "__main__":
    check()
    results = []
    for g in (*EVAL, more.NAME):
        with scope(g):
            results.extend(score(g))
    for r in results:
        print(r["uid"], r["before"]["iou"], r["after"]["iou"], r["after"]["excessM2"])
    write(OUT / "steps.json", results)

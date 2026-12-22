"""Save the reviewed layers separately from predictions, including the rejected first drafts."""

import numpy as np
from shapely import Polygon

from . import draft_eave_context as first
from .data_level_contours import dump
from .judge_level_contours import score
from .reserve_eave_context import INPUT, OUT, confirm, files, read, seal

REVIEW = OUT / "reviewed.json"


def reviewed_tip(before, selected):
    # The x-extreme belongs to the long side, not the visible end. Follow
    # polygon order from the far corner through the end's shallow bend.
    v = np.array(before[0][:-1])
    a = v[np.argmin(v[:, 0])]
    c = int(np.argmax(v[:, 1]))
    b = v[c]
    end = v[(c + 2) % len(v)]
    run = np.array(selected[0][:-1])
    hi = run[np.argmin(run[:, 1])]
    long = run[np.argmax(run[:, 0])]
    tip = first.meet(hi, long, b, end)
    return Polygon([a, hi, tip, b])


def main():
    m = read(first.DRAFTS)
    confirm(m["files"])
    pool = read(first.assessment.SHEET)
    pred = read(first.first.pred.PRED)
    ledger = read(first.first.ITEMS)
    rows = read(INPUT)["rows"]
    review = {}
    for k, record in m["rows"].items():
        r = rows[k]
        draft = pool[k]["draft"]
        p = draft["shape"]
        note = "The projected line adds a small sliver by the bin. The audited free-end option holds the left corner closer to the original. Only the disputed eave has an independent landmark estimate."
        if k == "217":
            p = dump(reviewed_tip(r["start"], pred[k]["first"]))
            note = "The first draft mistook the rightmost tree-side vertex for the end. The return runs across the last two spans. Extend it to the uninterrupted side and leave the brown section separate."
        v = score(
            dict(before=r["start"], draft=p, option=draft["shape"]),
            ledger[k]["reference"],
            r["g"],
            first.offer.others(rows, r),
        )
        print(k, v["draft"])
        review[k] = dict(
            sha=record["sha"],
            map=p,
            layers=record["layers"],
            registration=record["localShiftM"],
            comparison=v,
            reason=note,
            reading=record["note"],
            confidence="medium",
            mapOption=draft["shape"],
        )
    seal(
        REVIEW,
        dict(
            revision=2,
            reviewer="AI review after labels were visible",
            training=False,
            automatic=False,
            rows=review,
            files=files(
                first.DRAFTS,
                __file__,
                first.assessment.SHEET,
                first.first.ITEMS,
                first.first.pred.PRED,
            ),
        ),
    )


if __name__ == "__main__":
    main()

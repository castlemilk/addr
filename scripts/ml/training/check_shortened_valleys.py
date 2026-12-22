"""Shorten existing matched predictions on reserved roofs; score recovery of the measured common node."""

from itertools import combinations

import numpy as np

from ..scene_training import atomic_json
from . import evaluate_surveyed_endpoints as ev

OUTPUT = ev.data.OUT / "shortened-valleys.json"


def main():
    drawings, replay_refs, fresh_refs, _ = ev.sources()
    weights = ev.bench.read(ev.fit.WEIGHTS)["weights"]
    tests = []
    for uid, drawing in drawings.items():
        if uid in ev.TARGETS:
            continue
        fresh = drawing["group"] == "fresh"
        dataset = ev.data if fresh else ev.data.previous
        ref = (fresh_refs if fresh else replay_refs)[uid]
        g = drawing["g"]
        row = dataset.roster()[1][uid]
        cloud = ev.bench.later.points(
            uid, row["bounds"], g, register=ev.data.TEST_LATE if fresh else ev.data.previous.LATE
        )
        judge = ev.previous.surface.Judge(
            cloud, g, [j for j in ref["physicalJoins"] if j["verified"]]
        )
        labels = [np.asarray(q) * g for q in ref["refs"]["valley"] if judge.verify(q)["accepted"]]
        layer = drawing["automatic"]["v24.1"]
        lines = [r for r in layer["lines"] if r["kind"] == "valley"]
        xy = [np.asarray(r["points"]) * g for r in lines]
        matches = ev.bench.scoring.line_match_pairs(
            [p.tolist() for p in labels], [p.tolist() for p in xy]
        )
        frame = None
        for (a, i), (b, j) in combinations(matches, 2):
            x, y = np.unravel_index(
                np.argmin(np.linalg.norm(labels[a][:, None] - labels[b], axis=2)), (2, 2)
            )
            target = 0.5 * (labels[a][x] + labels[b][y])
            if np.linalg.norm(labels[a][x] - labels[b][y]) > 0.65:
                continue
            ends = [int(np.argmin(np.linalg.norm(xy[k] - target, axis=1))) for k in (i, j)]
            if any(
                np.linalg.norm(xy[k][at] - target) > 0.75
                for k, at in zip((i, j), ends, strict=True)
            ):
                continue
            if frame is None:
                im, roof, _, bounds, original = dataset.inputs(uid)
                early = ev.bench.raw.points(uid, bounds, g, register=dataset.EARLY)
                frame = ev.model.Evidence(im, roof, g, early, original, weights)
            for loss in (0.5, 1.0):
                clipped = {}
                for k, at in zip((i, j), ends, strict=True):
                    points = xy[k].copy()
                    direction, length = ev.model.unit(points[[at, 1 - at]])
                    if length - loss < 1.8:
                        break
                    points[at] += loss * direction
                    clipped[lines[k]["id"]] = {**lines[k], "points": (points / g).tolist()}
                if len(clipped) != 2:
                    continue
                damaged = {**layer, "lines": [clipped.get(r["id"], r) for r in layer["lines"]]}
                corrected = ev.model.correct(frame, damaged)
                result = {r["id"]: np.asarray(r["points"]) * g for r in corrected["lines"]}
                tips = [result[lines[k]["id"]][at] for k, at in zip((i, j), ends, strict=True)]
                err = float(np.linalg.norm(0.5 * (tips[0] + tips[1]) - target))
                gap = float(np.linalg.norm(tips[0] - tips[1]))
                tests.append(
                    dict(
                        id=uid,
                        group=drawing["group"],
                        lines=[lines[k]["id"] for k in (i, j)],
                        clippedFromEachM=loss,
                        remainingGapM=gap,
                        meetingPointErrorM=err,
                        restored=gap < 0.02 and err <= 0.65,
                    )
                )
    atomic_json(
        OUTPUT, dict(drawings=ev.digest(ev.PRED), sourceReferences=ev.digest(ev.REFS), cases=tests)
    )
    print(
        "Recovered",
        sum(row["restored"] for row in tests),
        "of",
        len(tests),
        "deliberately shortened junctions",
    )


if __name__ == "__main__":
    main()

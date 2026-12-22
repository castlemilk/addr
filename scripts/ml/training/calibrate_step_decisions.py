"""Choose the ambiguous-seam policy from actual model drawings on validation roofs."""

import numpy as np
from PIL import Image

from .. import small_roof_elbows as old
from .. import stepped_roof as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .score_stepped_roofs import shell
from .small_eave_returns import read, write
from .stepped_roof_samples import REPORT, WORK


def run():
    folder = WORK / "validation"
    refs = read(folder / "answers.json")
    pair = read(folder / "views.json")
    observed = []
    for row in read(folder / "inputs.json"):
        uid, g = row["id"], row["g"]
        base = read(folder / "predictions" / (uid + "-before.json"))
        graph = read(folder / "predictions" / (uid + "-parent.json"))
        candidates = model.valley_candidates(graph)
        if not candidates:
            continue
        im = Image.open(folder / (uid + ".png")).convert("RGB")
        views = (
            [Image.open(folder / (uid + "-paired.png")).convert("RGB")]
            if pair[uid]["accepted"]
            else []
        )
        points = np.array([line["points"] for line in candidates]) * 2
        scores = model.seam_scores(im, shell(base), g, points, views=views)
        marked = (np.array(refs[uid]["valleys"]) * g).tolist()
        inc = {line["id"] for line in old.review_bent_valleys(graph, 2 * g)["lines"]}
        watched = np.array([line["id"] not in inc for line in candidates])
        observed.append((uid, marked, (points * g).tolist(), scores, watched))
    card = read(model.WEIGHTS.with_suffix(".json"))

    def grade(choice):
        low, step, restore, maxstep = choice
        totals = np.zeros(2, int)
        for _, refs, points, sc, flags in observed:
            ss, sv = sc.T
            raised = (ss >= card["stepThreshold"]) & (sv <= card["maxValley"])
            uncertain = (sv <= low) & (ss >= step)
            keep = ~(raised | uncertain) & (~flags | ((sv >= restore) & (ss <= maxstep)))
            subset = [p for p, ok in zip(points, keep, strict=True) if ok]
            hit = len(line_match_pairs(refs, subset))
            totals += [hit, len(subset) - hit]
        return totals.tolist()

    # Choose the most conservative tied operating point, protecting measured valleys first.
    best = None
    for low in (0.0, 0.08, 0.14, 0.20, 0.26, 0.32, 0.38):
        for step in (0.04, 0.18, 0.30, 0.42, 0.54):
            for restore, maxstep in ((0.67, 0.32), (0.80, 0.22), (0.92, 0.12)):
                hit, extra = grade((low, step, restore, maxstep))
                key = (hit, -extra, -low, step, restore)
                if best is None or key > best[0]:
                    best = (key, low, step, restore, maxstep)
    _, low, step, restore, maxstep = best
    card.update(
        uncertainValley=low, uncertainStep=step, restoreValley=restore, restoreMaxStep=maxstep
    )
    write(model.WEIGHTS.with_suffix(".json"), card)
    training = read(REPORT / "training.json")
    training["validationDrawings"] = dict(
        roofsWithValleyProposals=len(observed),
        operatingPoint=card,
        matched=best[0][0],
        false=-best[0][1],
    )
    write(REPORT / "training.json", training)
    print(training["validationDrawings"], flush=True)


if __name__ == "__main__":
    run()

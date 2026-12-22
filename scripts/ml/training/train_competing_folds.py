"""Learn which of two competing creases can be removed without losing a surveyed fold."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import roof_line_continuity as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from .continuity_cases import cases
from .edit_crest_weights import write_atomic_npz
from .prepare_roof_crests import jobs
from .train_line_continuity import WORK, coefficients, load_weights


def area(job):
    import hashlib

    cv2.setNumThreads(1)
    w = load_weights()
    features = []
    labels = []
    sources = []
    for uid, photo, roof, g, refs, _ in cases(job):
        if not roof.is_valid:
            continue
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "big")
        )
        frame = model.Aerial(photo, roof, g)
        base = model.v11.predict(photo, roof, g)["reviewCrests"]
        base_rows = base["lines"]

        def record(first, second, s1, s2, source, *, frame=frame, g=g, refs=refs):
            band = model.overlap(np.array(first["points"]), np.array(second["points"]), g)
            if band is None:
                return
            kind = first["kind"]
            gt = (np.asarray(refs[kind]) * g).tolist()
            pp = [(np.array(r["points"]) * g).tolist() for r in (first, second)]
            n = len(line_match_pairs(gt, pp))
            m = coverage(gt, pp)["human"]["matchedM"]
            for a, b, sa, sb, ba in (
                (first, second, s1, s2, band),
                (second, first, s2, s1, (band[1], band[0], band[2])),
            ):
                left = [a, *model.remainders(frame, b, a)]
                xy = [(np.array(r["points"]) * g).tolist() for r in left]
                delta = len(line_match_pairs(gt, xy)) - n
                loss = m - coverage(gt, xy)["human"]["matchedM"]
                if delta < 0 or loss > 0.55:
                    label = 0
                elif delta >= 0 and loss < 0.22:
                    label = 1
                else:
                    continue
                features.append(model.pair_inputs(frame, a, b, ba, sa, sb))
                labels.append(label)
                sources.append(source)

        trace, _ = model.prepare_layer(frame, base, w)
        for i, j in combinations(trace, 2):
            a, b = base_rows[i], base_rows[j]
            if a["kind"] == b["kind"]:
                record(a, b, trace[i][-1], trace[j][-1], 0)
        # Train on genuinely distinct close parallel surveyed creases as well as competing cap traces.
        for kind in model.KINDS:
            truth = np.array(refs[kind], float).reshape(-1, 2, 2)
            if not len(truth):
                continue
            bank = [
                dict(
                    id="survey-" + str(i),
                    kind=kind,
                    points=p.tolist(),
                    score=float(rng.uniform(0.5, 0.96)),
                )
                for i, p in enumerate(truth)
            ]
            pairs = []
            for i, j in combinations(range(len(bank)), 2):
                if model.overlap(truth[i], truth[j], g) is not None:
                    pairs.append((i, j, 2))
            for i in rng.permutation(len(truth))[:3]:
                a = truth[i]
                u, length = model.unit(a)
                if length * g < 2.0:
                    continue
                normal = model.perpendicular(u)
                # Include competitors that stop early or extend beyond the correct junction.
                lo, hi = rng.uniform(-0.14, 0.42), rng.uniform(0.63, 1.22)
                drift = rng.choice([-1, 1]) * rng.uniform(0.20, 1.42) / g
                offset = drift + np.array([-0.5, 0.5]) * rng.uniform(-0.45, 0.45) / g
                b = a[0] + np.array([lo, hi])[:, None] * (a[1] - a[0]) + offset[:, None] * normal
                if not frame.safe.covers(LineString(b)):
                    continue
                j = len(bank)
                bank.append(
                    dict(
                        id="rival-" + str(j),
                        kind=kind,
                        points=b.tolist(),
                        score=float(rng.uniform(0.48, 0.97)),
                    )
                )
                pairs.append((i, j, 1))
            if not pairs:
                continue
            packet = {**base, "lines": base_rows + bank}
            data, _ = model.prepare_layer(frame, packet, w)
            for i, j, source in pairs:
                if (a := data.get(len(base_rows) + i)) is not None and (
                    b := data.get(len(base_rows) + j)
                ) is not None:
                    record(bank[i], bank[j], a[-1], b[-1], source)
    print("Trained pair inputs", job[0], len(labels), flush=True)
    return np.asarray(features), np.asarray(labels, int), np.asarray(sources, int)


def fit():
    with ProcessPoolExecutor(5) as pool:
        sets = list(pool.map(area, [j for j in jobs("train") if j[1] == "bern"]))
    x, y, source = [np.concatenate(a) for a in zip(*sets, strict=True)]
    w = load_weights()
    w["pair"], w["pairBias"] = coefficients(x, y, optical=False)
    write_atomic_npz(WORK / "weights.npz", w)
    atomic_json(
        WORK / "pair-fit.json",
        dict(
            safe=int(y.sum()),
            unsafe=int((y == 0).sum()),
            actualModelPairs=int((source == 0).sum()),
            perturbedRivals=int((source == 1).sum()),
            distinctSurveyPairDirections=int((source == 2).sum()),
        ),
    )


if __name__ == "__main__":
    fit()

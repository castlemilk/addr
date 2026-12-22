"""Recheck two disputed crossings on the original surveys and on each native photograph."""

import cv2
import numpy as np

from . import evaluate_joined_gables as evaluation
from . import evaluate_ridge_selection as earlier

data, cases, old, model, OUT = (
    evaluation.data,
    evaluation.cases,
    evaluation.old,
    evaluation.model,
    evaluation.OUT,
)


def photographed_fork(image, ref, g):
    """Find where two diverging hip traces meet the incoming crest in this local review window."""
    base, tip = ref
    u = model.geo.unit(tip - base)
    n = model.geo.normal(u)
    pix = np.asarray(image.convert("RGB"), "float32") / 255
    gray = cv2.cvtColor(pix, cv2.COLOR_RGB2GRAY)
    sm = cv2.GaussianBlur(gray, (0, 0), 1.0)

    def sample(points):
        shape = points.shape[:-1]
        p = points.reshape(-1, 2).astype("float32")
        return np.concatenate(
            [
                cv2.remap(
                    sm,
                    v[:, 0, None],
                    v[:, 1, None],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).ravel()
                for v in np.array_split(p, max(1, (len(p) + 15999) // 16000))
            ]
        ).reshape(shape)

    # Candidate junctions cover the survey tip and the adjacent roof, independent of model output.
    x, y = np.meshgrid(np.arange(-3.8, 3.85, 0.15), np.arange(-1.55, 1.60, 0.12))
    centers = tip + x.reshape(-1, 1) * u / g + y.reshape(-1, 1) * n / g

    def ray(v):
        perp = model.geo.normal(v)
        along = np.linspace(0.28, 2.45, 15) / g
        points = centers[:, None] + along[None, :, None] * v
        # Signed, sustained face contrast discounts fittings and tile texture.
        strips = sample(
            points[:, :, None]
            + np.array([-0.30, -0.16, 0.16, 0.30])[None, None, :, None] / g * perp
        )
        contrast = strips[:, :, 2:].mean(2) - strips[:, :, :2].mean(2)
        signed = abs(np.mean(contrast, 1))
        return 0.45 * signed + 0.55 * np.minimum(
            abs(contrast[:, :7].mean(1)), abs(contrast[:, 7:].mean(1))
        ) * (np.sign(contrast[:, :7].mean(1)) == np.sign(contrast[:, 7:].mean(1)))

    central = ray(-u)
    angles = np.deg2rad([29, 36, 43, 50, 57, 64])
    arms = [
        np.stack([ray(np.cos(a) * u + sign * np.sin(a) * n) for a in angles]) for sign in (-1, 1)
    ]
    left, right = [p.max(0) for p in arms]
    # An uninterrupted straight shadow has no distinct outgoing shoulders.
    tail = ray(u)
    score = (central * np.sqrt(left * right)) ** 0.50 - 0.30 * tail
    k = int(np.argmax(score))
    point = centers[k]
    return dict(
        points=point.tolist(),
        score=float(score[k]),
        incoming=float(central[k]),
        shoulders=[float(left[k]), float(right[k])],
        straightBeyond=float(tail[k]),
        distanceToSurveyTipM=float(np.linalg.norm(point - tip) * g),
        sideOfSurveyM=float((point - tip) @ n * g),
        alongFromSurveyTipM=float((point - tip) @ u * g),
    )


def offset():
    flagged = old.read(data.PARENT / "fresh/new-false-joins.json")[0]
    records = data.records("offset")
    i = next(
        i
        for i, r in enumerate(records)
        if r["source"] == flagged["source"] and r["peer"] == flagged["peer"]
    )
    r = records[i]
    draws = list(old.corpus.records(OUT / "offset/drawings.jsonl"))[i]
    stat = old.read(OUT / "offset/per-pair.json")[i]
    mark = stat["marks"][0]
    g = r["g"]
    target = np.array(mark["far"]) * g
    near = np.array(mark["near"]) * g
    u = model.geo.unit(target[1] - target[0])
    n = model.geo.normal(u)
    flights = data.native.native.source.bank.source_sets()[r["tile"]]
    rec = dict(
        source=r["source"],
        peer=r["peer"],
        tile=r["tile"],
        g=g,
        surveyLengthM=float(np.linalg.norm(target[1] - target[0])),
        drawings={},
        photographs={},
        candidates={},
    )
    for arm in evaluation.ARMS:
        candidate = draws[arm]
        options = []
        for link, z in zip(candidate["lines"], candidate["ownedSource"], strict=True):
            q = np.array(link["points"]) * g
            s = np.array(z) * g
            if link["incomingEnd"] == 0:
                s = s[::-1]
            options.append(
                dict(
                    path=(q / g).tolist(),
                    lengthM=float(np.linalg.norm(q[1] - q[0])),
                    endErrorsM=np.linalg.norm(q - target, axis=1).tolist(),
                    sideOffsetM=((q - target) @ n).tolist(),
                    shortByM=float((target[1] - q[1]) @ u),
                    sourceErrorsM=np.linalg.norm(s - near, axis=1).tolist(),
                )
            )
        rec["drawings"][arm] = dict(
            misses=stat[arm]["misses"], false=stat[arm]["false"], choices=options
        )
    for mode, im in (("primary", cases.image(r)), ("second", data.second(r))):
        res = photographed_fork(im, target / g, g)
        res.update(
            year=flights["year" if mode == "primary" else "secondYear"], source=flights[mode]["url"]
        )
        rec["photographs"][mode] = res
    shell = cases.prior.footprint(r["sourceEave"])
    item = dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])
    old_pack = model.parent.choices(cases.image(r), shell, g, r["sourceLines"], item)
    pool = model.enumerate_paths(cases.image(r), shell, g, r["sourceLines"], item, data.second(r))
    for arm, paths in (
        ("before", np.array([np.stack([p.near, p.far]) for p in old_pack.proposals])),
        ("dual", pool.paths),
    ):
        a = earlier.cases.line_match_pairs
        # Count one-to-one eligibility independently for each candidate.
        good = [
            p
            for p in paths
            if a([target.tolist()], [p[1].tolist()]) and a([near.tolist()], [p[0].tolist()])
        ]
        full = sum(bool(cases.measure([target.tolist()], [p[1].tolist()])["whole"]) for p in good)
        full_receiving = sum(
            bool(cases.measure([target.tolist()], [p[1].tolist()])["whole"]) for p in paths
        )
        rec["candidates"][arm] = dict(
            paths=len(paths), both=len(good), wholePeer=full, wholeReceivingAlone=full_receiving
        )
    old.corpus.save(OUT / "offset/recheck.json", rec)
    print(rec["drawings"], rec["photographs"], rec["candidates"], flush=True)


def st_gallen():
    check = old.read(data.PARENT / "flagged-join.json")
    r = earlier.rows("flagged")[0]
    d = evaluation.draw(r)
    expected = np.array(check["fits"]["peer"]["nativePoints"]) * r["g"]
    references, _ = cases.reference(r)
    out = {}
    for arm in evaluation.ARMS:
        vals = d[arm]["lines"]
        s, _ = cases.assess(vals, references, r["g"])
        errors = []
        for q in vals:
            path = np.array(q["points"]) * r["g"]
            errors.append(
                min(
                    (np.linalg.norm(p - expected, axis=1).tolist() for p in (path, path[::-1])),
                    key=max,
                )
            )
        out[arm] = dict(drawn=len(vals), officialFalse=s["false"], endErrorsToPlanesM=errors)
    old.corpus.save(
        OUT / "plane-recheck.json",
        dict(
            source=r["source"],
            peer=r["peer"],
            surveyLengthM=check["fits"]["peer"]["independentLengthM"],
            heightGapM=check["independentHeightGapM"],
            drawings=out,
        ),
    )


if __name__ == "__main__":
    offset()
    st_gallen()

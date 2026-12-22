"""Learn to keep a fully or partly supported photographed run from real automatic drawings."""

from collections import Counter

import numpy as np

from .. import valley_colour_spans as model
from .small_eave_returns import digest, read, write
from .train_valley_colour_spans import WORK, fit_head
from .valley_span_metrics import measure


def observations():
    out = []
    for r in read(WORK / "drawn-development.json"):
        p, x, valid = np.array(r["core"]), np.array(r["coreX"]), np.array(r["coreValid"])
        ref, other = r["ref"], r["other"]
        base = measure(ref, other)
        y = []
        length = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
        for q, size in zip(p, length, strict=True):
            b = measure(ref, [*other, q.tolist()])
            y.append(
                [
                    len(b["matches"]) - len(base["matches"]),
                    np.clip((b["coveredM"] - base["coveredM"]) / size, 0, 1),
                    np.clip((b["unsupportedM"] - base["unsupportedM"]) / size, 0, 1),
                ]
            )
        out.append(
            dict(
                id=r["id"],
                region=r["region"],
                x=x,
                p=p,
                y=np.array(y),
                valid=valid,
                source=r["action"],
            )
        )
    return out


def fit():
    cases = observations()

    # Neighbouring calibration tiles are one region for spatial cross-validation.
    def region(k):
        return "2665-66" if k in ("2665-1258", "2666-1258") else k

    areas = sorted({region(r["region"]) for r in cases})
    freq = Counter(r["id"] for r in cases)
    records = []
    for hold in [*areas, "release"]:
        train = [c for c in cases if region(c["region"]) != hold]
        x = np.concatenate([c["x"][c["valid"]] for c in train])
        y = np.concatenate([c["y"][c["valid"]] for c in train])
        w = np.concatenate([np.full(c["valid"].sum(), 1 / np.sqrt(freq[c["id"]])) for c in train])
        head = fit_head(x, y, w, 9, 6)
        if hold == "release":
            file = model.MODEL.with_name(model.MODEL.name + "-retention.npz")
            np.savez_compressed(file, **head)
            continue
        for c in cases:
            if region(c["region"]) != hold:
                continue
            score = model.retention_scores(c["p"], c["x"], head)
            j = int(np.where(c["valid"], score, -np.inf).argmax())
            val = c["y"][j]
            size = np.linalg.norm(c["p"][j, 1] - c["p"][j, 0])
            who = c["source"]
            records.append(
                dict(
                    region=hold,
                    score=float(score[j]),
                    hit=float(val[0]),
                    length=float(val[1] * size),
                    extra=float(val[2] * size),
                    source=who,
                )
            )
    options = []
    for threshold in [*np.arange(0.0, 4.1, 0.10), 100.0]:
        rows = [r for r in records if r["score"] >= threshold]
        hit = sum(r["hit"] for r in rows)
        fp = len(rows) - hit
        length = sum(r["length"] for r in rows)
        extra = sum(r["extra"] for r in rows)
        if hit >= fp and length >= extra:
            options.append(
                (
                    2.5 * hit - 2.7 * fp + length - extra,
                    threshold,
                    len(rows),
                    int(hit),
                    int(fp),
                    length,
                    extra,
                )
            )
    _, threshold, kept, hit, false, length, extra = max(options, key=lambda z: (z[0], z[1]))
    fit = dict(
        weights=digest(file),
        placement=model.photo_model()[0]["weights"],
        threshold=float(threshold),
        areas=areas,
        roofs=len(freq),
        naturalBranches=len(cases),
        candidates=sum(r["valid"].sum().item() for r in cases),
        heldOut=dict(
            accepted=kept,
            matched=hit,
            false=false,
            coveredM=round(length, 3),
            unsupportedM=round(extra, 3),
        ),
        decisions=Counter(r["source"] for r in cases),
    )
    write(model.MODEL.with_name(model.MODEL.name + "-retention.json"), fit)
    write(WORK / "retention-cross-validation.json", records)
    print(fit, flush=True)


if __name__ == "__main__":
    fit()

"""Read truth only after the immutable 225-case output and all source hashes verify."""

from collections import defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import judge_level_contours as prior
from . import predict_roof_context as pred
from .data_level_contours import dump
from .reserve_roof_context import BASE, FIXED, OUT, PREVIOUS, WORK, digest, read, seal, verify

ITEMS = WORK / "items.json"
SCORE = OUT / "comparison.json"


def grade(drawings, ref, g, near):
    if drawings["before"] is not None:
        return prior.score(drawings, ref, g, near)
    # No wide detection. Count a miss and zero overlap. The entire fallback is new area.
    truth = Polygon(*ref)
    scores = {}
    for k, q in drawings.items():
        if q is None:
            scores[k] = dict(
                iou=0.0,
                maxM=None,
                extra=0.0,
                missing=truth.area * g * g,
                coverage=0.0,
                addedM2=0.0,
                outsideM2=0.0,
                contact=False,
                substantial=True,
                changed=False,
                falseAdd=False,
                falseCut=False,
            )
            continue
        a = Polygon(*q)
        val = prior.measure(Polygon(), a, truth, g)
        val.update(
            coverage=round(prior.covered(a, truth, g), 7),
            addedM2=round(a.area * g * g, 4),
            outsideM2=round((a - truth).area * g * g, 4),
            contact=any(a.intersection(k).area * g * g > 0.01 for k in near),
        )
        scores[k] = val
    return scores


def failed(z):
    return z["maxM"] is None or z["maxM"] > 0.35


def summarize(rows):
    stats = {}
    b = [r["values"]["before"] for r in rows]
    for name in rows[0]["values"]:
        a = [r["values"][name] for r in rows]
        stats[name] = dict(
            n=len(a),
            misses=sum(map(failed, a)),
            absent=sum(z["maxM"] is None for z in a),
            gained=sum(failed(y) and not failed(x) for x, y in zip(a, b, strict=True)),
            lost=sum(not failed(y) and failed(x) for x, y in zip(a, b, strict=True)),
            iou=round(sum(z["iou"] for z in a) / len(a), 6),
            above90=sum(z["iou"] >= 0.90 for z in a),
            wins=sum(x["iou"] > y["iou"] for x, y in zip(a, b, strict=True)),
            worse=sum(x["iou"] < y["iou"] for x, y in zip(a, b, strict=True)),
            **{
                f: sum(z[f] for z in a)
                for f in ("falseAdd", "falseCut", "contact", "changed", "substantial")
            },
            **{
                f: round(sum(z[f] for z in a), 3)
                for f in ("missing", "extra", "addedM2", "outsideM2")
            },
        )
    return stats


def address(a):
    if len(a["annotations"]) != 1:
        raise ValueError("Ambiguous scopes")
    z = a["annotations"][0]
    dx, dy = np.subtract(a["bounds"][:2], a["context"]["bounds"][:2])
    p = translate(Polygon(z["ring"], z["holes"]), float(dx), float(dy))
    if not p.is_valid:
        raise ValueError("bad outline")
    return dump(p)


def ceiling(options, truth, g):
    y = Polygon(*truth)
    values = [
        prior.measure(Polygon(*options[0]["shape"]), Polygon(*v["shape"]), y, g) for v in options
    ]
    return dict(
        gap=min(z["maxM"] for z in values),
        best=max(z["iou"] for z in values),
        good=any(z["maxM"] <= 0.35 for z in values),
        improve=any(
            z["iou"] > values[0]["iou"] + 0.002 and not (z["falseAdd"] or z["falseCut"])
            for z in values
        ),
    )


def main():
    verify()
    if pred.bind() != read(pred.LOCK)["files"]:
        raise ValueError("input drift")
    windows = {x["id"]: x for x in read(pred.WINDOWS)}
    raw = read(pred.PRED)
    older = {v["id"]: v for v in read(PREVIOUS / "items.json")[:190]}
    photos = {v["id"]: v for v in read(pred.PHOTO)["rows"] if v["kind"] == "local"}
    reserved = {str(v["n"]): v for v in read(pred.ARCHIVE)["cases"]}
    held = {v["id"]: v for v in read(BASE / "check-levels.json")["rows"]}
    cat = {v["code"]: v for v in read(FIXED)}
    world = {
        older[k]["code"]: Polygon(*v["drawings"]["before"])
        for k, v in raw.items()
        if v["role"] == "local"
    }
    sets = defaultdict(list)
    rows = []
    opts = {v["id"]: v["options"] for v in read(pred.DATA)["rows"]}
    for k, r in raw.items():
        d = r["drawings"].copy()
        w = windows[k]
        g = w["g"]
        near = []
        secondary = None
        group = r["role"]
        if group == "local":
            b = older[k]
            if b["drawings"]["before"] != d["before"] or b["sha"] != w["sha"]:
                raise ValueError(k)
            code = b["code"]
            near = list(prior.pred.neighbours(world[code], code, world, cat))
            d.update(oldDraft=b["drawings"]["raw"], oldGuard=b["drawings"]["checked"])
            group = b["group"]
            ref = b["truth"]
            title = b["title"]
            secondary = photos[k]["targets"].get(group + "_review", {}).get("truth")
        elif group == "challenge":
            a = reserved[k]
            if a["context"]["chipSha256"] != w["sha"]:
                raise ValueError(k)
            ref = address(a)
            title = k + " · " + a["address"].title().replace(" Mooroolbark 3138", "")
        else:
            a = held[k]
            if a["sha"] != w["sha"]:
                raise ValueError(k)
            ref = a["full"]
            secondary = a["primary"]
            title = k + " · " + a["note"]
            near = [Polygon(*v["full"]) for i, v in held.items() if v["src"] == a["src"] and i != k]
        scores = grade(d, ref, g, near)
        if group in ("edited", "accepted"):
            for stage, earlier in [
                ("before", "before"),
                ("oldDraft", "raw"),
                ("oldGuard", "checked"),
            ]:
                if scores[stage] != b["values"][earlier]:
                    raise ValueError(("legacy", k, stage))
        row = dict(
            r,
            drawings=d,
            title=title,
            group=group,
            truth=ref,
            alt=secondary,
            values=scores,
            ceiling=ceiling(opts[k], ref, g),
        )
        if secondary:
            name = "primary" if group == "previous" else group + "_review"
            row["photoValues"] = grade(d, secondary, g, near)
            sets[name].append(dict(values=row["photoValues"]))
        rows.append(row)
        sets[group].append(row)
    stats = {a: summarize(v) for a, v in sets.items()}
    if [len(sets[z]) for z in ("edited", "accepted", "previous", "challenge")] != [56, 134, 14, 21]:
        raise ValueError("count")
    seal(ITEMS, rows)
    limits = {
        k: dict(
            count=len(v),
            canPass=sum(z["ceiling"]["good"] for z in v),
            substantialGain=sum(z["ceiling"]["improve"] for z in v),
            bestMean=sum(z["ceiling"]["best"] for z in v) / len(v),
        )
        for k, v in sets.items()
        if "ceiling" in v[0]
    }
    seal(SCORE, dict(lock=digest(pred.LOCK), items=digest(ITEMS), scores=stats, ceilings=limits))
    for k, z in stats.items():
        print(
            k,
            {
                key: (s["misses"], s["falseAdd"], s["falseCut"], s["iou"], s["changed"])
                for key, s in z.items()
                if key in ("before", "draft", "after")
            },
        )


if __name__ == "__main__":
    main()

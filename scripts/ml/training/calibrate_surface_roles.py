"""Calibrate structural decisions on separate aerials. Keep repetitions grouped."""

from collections import Counter, defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate
from shapely.ops import unary_union

from ..surface_roles import iou
from . import decode_surface_roles as dec
from . import train_surface_roles as tr
from .reserve_surface_roles import LABELS, OUT, confirm, files, read, seal, verify

POLICY = OUT / "calibration.json"


def compare_inputs(data, labels, model):
    examples = [
        (k, z)
        for k, r in data.items()
        if labels[k]["role"] == "calibration"
        for z in r["visual"]
        if z["weight"]
    ]
    result = tr.predict(model["type"], [z["visual"] for _, z in examples])
    checks = [
        dict(
            roof=k,
            read=z["appearance"],
            suggested=max(p, key=p.get),
            votes=round(max(p.values()), 4),
        )
        for (k, z), p in zip(examples, result, strict=True)
    ]
    return dict(examples=checks, agree=sum(z["read"] == z["suggested"] for z in checks))


def test_frame(r, frame, z):
    p = Polygon(*frame["start"])
    q = Polygon(*z["final"])
    y = Polygon(*r["full"])
    area = frame["g"] ** 2
    add = q - p
    ok = (y & add).area
    return dict(
        before=iou(p, y),
        after=iou(q, y),
        correct=ok * area,
        out=(add.area - ok) * area,
        falseAdd=bool(add.area * area > 0.01 and ok < 0.65 * add.area),
        changed=bool(add.area * area > 0.01),
    )


def summary(records):
    return {
        mode: dict(
            n=len(cases),
            changed=sum(z["changed"] for z in cases),
            falseAdd=sum(z["falseAdd"] for z in cases),
            insideM2=round(sum(z["correct"] for z in cases), 2),
            outsideM2=round(sum(z["out"] for z in cases), 2),
            before=round(float(np.mean([z["before"] for z in cases])), 6),
            after=round(float(np.mean([z["after"] for z in cases])), 6),
        )
        for mode, cases in records.items()
    }


def assess(rows, labels, t):
    results = defaultdict(list)
    for k, m, frame in rows:
        case = dec.decode(frame, [], t)
        test = test_frame(labels[k], frame, case)
        test.update(roof=k, mode=m)
        results[m if m in ("intact", "stripped") else "raw"].append(test)
    return results


def role_stats(rows, labels, t):
    confusion = defaultdict(Counter)
    per_layer = []
    detail = []
    for k, m, frame in rows:
        z = dec.decode(frame, [], t)
        dec.finish_parts(z, frame["g"])
        if m in ("intact", "stripped"):
            continue
        r = labels[k]
        for i, o in enumerate(z["layers"]):
            b = Polygon(*o["shape"])
            actual = tr.target(b, r)
            if actual == "mixed":
                continue
            old = "main" if not i else "separate"
            naive = "main" if not i else ("attached" if o["inside"] > 0.55 else "separate")
            for name, value in [("single", old), ("inside", naive), ("learned", o["affiliation"])]:
                confusion[name][actual + " -> " + value] += 1
        full = Polygon(*r["full"])
        body = Polygon(*r["primary"])
        target = full - body
        pred = unary_union([Polygon(*a["shape"]) for a in z["surfaces"] if a["role"] == "attached"])
        initial = translate(Polygon(*frame["start"]), *dec.shift(frame))
        main = translate(Polygon(*z["final"]), *dec.shift(frame)) - pred
        per_layer.append(
            dict(
                k=k,
                mode=m,
                wholeAsMain=iou(initial, body),
                body=iou(main, body),
                attached=iou(pred, target) if target.area * r["g"] ** 2 > 1 else None,
            )
        )
        for item in r["readings"]:
            area = Polygon(*item["shape"])
            detail.append((k, m, round((pred & area).area / area.area, 3)))
    return dict(
        matrices={k: dict(c) for k, c in confusion.items()},
        views=len(per_layer),
        main={
            key: round(
                float(np.mean([item[key] for item in per_layer if item[key] is not None])), 5
            )
            for key in ("wholeAsMain", "body", "attached")
        },
        covers=detail,
        halfCovered=sum(tup[2] >= 0.5 for tup in detail),
    )


def main():
    verify()
    confirm(read(tr.TRAINED)["files"])
    data = read(tr.DATA)
    labels = read(LABELS)["rows"]
    net = tr.load()
    rows = list(tr.frames(data, labels, "calibration"))
    tr.infer(net, [z for _, _, z in rows])
    grid = {}
    reports = {}
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:
        records = assess(rows, labels, t)
        reports[t] = records
        grid[t] = summary(records)

    def score(t):
        vals = grid[t]
        if any(o["falseAdd"] for o in vals.values()) or vals["intact"]["changed"]:
            return -1
        return sum(s["after"] - s["before"] for s in vals.values())

    t = max(grid, key=lambda h: (score(h), h if h <= 0.8 else -h))
    uses = compare_inputs(data, labels, net)
    roles = role_stats(rows, labels, t)
    seal(
        POLICY,
        dict(
            threshold=t,
            grid=grid,
            changes=[z for g in reports[t].values() for z in g if z["changed"]],
            appearance=uses,
            roles=roles,
            files=files(__file__, dec.__file__, tr.TRAINED),
        ),
    )
    print("threshold", t, "use agreement", uses["agree"], len(uses["examples"]))
    print(grid[t])
    print(roles["main"], roles["matrices"]["learned"])


if __name__ == "__main__":
    main()

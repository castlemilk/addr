"""Select the application margin by the independent calibration homes. Freeze before comparison."""

from pathlib import Path

from shapely.geometry import shape

from .. import roof_local_repair as model
from . import inputs_local_returns as inp
from . import judge_whole_eaves as judge
from . import prepare_local_returns as prep
from . import protect_eave_realign as corners
from .reserve_local_returns import OUT, WORK, check, digest, read, save

LOCK = OUT / "trial.json"
PRED = WORK / "predictions.json"
BANDS = (0.0, 0.12, 0.25, 0.38, 0.50, 0.65)


def pairs(group):
    metas = inp.observations()[group]
    offers = prep.read_candidates()[group]
    for r, t in zip(metas, offers, strict=True):
        yield r, inp.load_case(r), {k: inp.source.poly(q) for k, q in t.items()}


def calibrate():
    rows = []
    dev = read(inp.trainer.LABELS)["rows"]
    for r, (p, g, d), c in pairs("calibration"):
        label = dev[r["code"]]
        if not label["eligible"] or label["role"] != "calibration":
            raise ValueError("Calibration split")
        rows.append((r, (p, g, d), c, shape(label["full"])))
    results = []
    for margin in BANDS:
        changes = 0
        errors = 0
        gain = 0.0
        for r, (p, g, d), offers, y in rows:
            q, _ = model.select(p, g, d, offers, margin)
            if p.equals(q):
                continue
            changes += 1
            old = judge.measure(p, p, y, g)
            trial = judge.measure(p, q, y, g)
            gain += trial["iou"] - old["iou"]
            if (
                r["kind"] == "intact"
                or corners.loss(p, q, y, g)["lost"]
                or trial["falseCut"]
                or trial["falseAdd"]
                or trial["iou"] < old["iou"]
                or trial["maxM"] > old["maxM"] + 0.01
            ):
                errors += 1
        results.append(
            dict(margin=margin, meanDelta=gain / len(rows), changes=changes, errors=errors)
        )
    print(results)
    ok = [r for r in results if r["errors"] == 0 and r["meanDelta"] > 0]
    return dict(
        results=results, chosen=max(ok, key=lambda x: x["meanDelta"])["margin"] if ok else None
    )


def scoreless(row, p, g, d, choices, margin):
    if margin is None:
        raise ValueError("No margin cleared validation")
    shapes, status = model.outlines(p, g, d, choices, margin)
    if not all(q.is_valid and not q.is_empty for q in shapes.values()):
        raise ValueError(row["code"])
    image = row["photo"]
    return dict(
        code=row["code"],
        kind=row["kind"],
        photo=image,
        g=g,
        axes=d["axes"].tolist(),
        shapes={k: inp.source.dump(q) for k, q in shapes.items()},
        status=status,
        primary=inp.source.dump(choices["primary"]),
    )


def predict(margin):
    for k in ("local", "check", "calibration", "train"):
        pred = [scoreless(r, *t, c, margin) for r, t, c in pairs(k)]
        print(k, len(pred), sum(r["status"] in ("joined ends", "setback") for r in pred))
        yield k, pred


def signature():
    return {
        str(f): digest(f)
        for f in (
            Path(__file__),
            Path(model.__file__),
            Path(corners.__file__),
            Path(judge.__file__),
            inp.INPUT,
            inp.trainer.FIT,
            prep.CANDIDATES,
            PRED,
        )
    }


def main():
    inp.init()
    check()
    cal = calibrate()
    save(PRED, dict(predict(cal["chosen"])))
    save(LOCK, dict(calibration=cal, files=signature()))
    print("sealed", digest(LOCK))


if __name__ == "__main__":
    main()

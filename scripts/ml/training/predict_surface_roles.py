"""Lock all 190 native predictions before joining the archived references."""

from collections import Counter
from pathlib import Path

from . import calibrate_surface_roles as cal
from . import decode_surface_roles as dec
from . import extract_surface_roles as extract
from . import offer_eave_context as offer
from . import offer_run_offsets as risk
from . import predict_run_offsets as collisions
from . import train_surface_roles as tr
from .reserve_surface_roles import (
    OUT,
    PACKET,
    ROOT,
    SPLIT,
    WORK,
    confirm,
    files,
    read,
    seal,
    verify,
)

PRED = WORK / "predictions.json"
LOCK = OUT / "predictions-lock.json"
SURFACES = ROOT / "components.json"
JUDGE = Path(__file__).with_name("judge_surface_roles.py")


def signature():
    return files(
        __file__,
        SPLIT,
        extract.RECORD,
        tr.TRAINED,
        cal.POLICY,
        dec.__file__,
        PACKET,
        offer.__file__,
        collisions.__file__,
        risk.__file__,
        PRED,
        SURFACES,
        JUDGE,
    )


def check():
    verify()
    for path in (extract.RECORD, tr.TRAINED, cal.POLICY):
        confirm(read(path)["files"])


def predict():
    check()
    rows = read(PACKET)["rows"]
    dataset = read(extract.LOCAL)
    threshold = read(cal.POLICY)["threshold"]
    if rows.keys() != dataset.keys() or len(rows) != 190:
        raise ValueError("Partial inputs")
    tr.infer(tr.load(), list(dataset.values()))
    predictions = {}
    for k, r in rows.items():
        frame = dataset[k]
        if frame["start"] != r["start"] or frame["g"] != r["g"]:
            raise ValueError("Start drift")
        predictions[k] = dec.decode(frame, offer.others(rows, r), threshold)
    collisions.resolve(rows, predictions)
    for k, z in predictions.items():
        dec.finish_parts(z, rows[k]["g"])
    return predictions


def export(pred):
    photos = read(PACKET)["photos"]
    return {
        k: dict(
            sha=photos[k]["sha"],
            frame="native Vicmap pixels",
            role="trial, not training labels",
            photoOffsetM=r["alignment"]["shiftM"],
            regions=r["layers"],
            partition=r["surfaces"],
        )
        for k, r in pred.items()
    }


def main():
    out = predict()
    seal(PRED, out)
    seal(SURFACES, export(out))
    seal(LOCK, dict(files=signature()))
    print(Counter(z["reason"] for z in out.values()))


if __name__ == "__main__":
    main()

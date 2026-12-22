"""Freeze outputs prior to grading. A blocked preferred fit never licenses another change."""

from collections import Counter

from shapely import Polygon
from shapely.affinity import translate

from . import offer_run_offsets as engine
from . import select_run_offsets as selection
from .reserve_run_offsets import CACHE, OUT, SPLIT, WORK, digest, read, seal, verify

PRED = WORK / "predictions.json"
LOCK = OUT / "predictions-lock.json"


def resolve(rows, output):
    additions = {}
    for k, z in output.items():
        if z["picks"]["final"] is not None:
            additions[k] = Polygon(*z["final"]) - Polygon(*rows[k]["start"])
    bad = set()
    for k, a in additions.items():
        if a.is_empty or k != rows[k]["source"]:
            continue
        for j, dx, dy in rows[k]["peers"]:
            if j not in additions or additions[j].is_empty:
                continue
            if a.distance(translate(additions[j], dx, dy)) * rows[k]["g"] < 0.2:
                bad.update([k, j])
    for k in bad:
        output[k]["picks"]["final"] = None
        output[k]["reason"] = "competing changes"
        output[k]["final"] = rows[k]["start"]


def predict(rows, t):
    output = {}
    for k, r in rows.items():
        pool = r["choices"]
        picks = {
            name: next((i for i, o in enumerate(pool) if o["kind"] == name), None)
            for name in ("rigid", "independent", "connected")
        }
        picks["top"] = max(range(len(pool)), key=lambda i: pool[i]["score"], default=None)
        picks["final"], reason = selection.pick(r, t)
        shape = r["start"] if picks["final"] is None else pool[picks["final"]]["shape"]
        output[k] = dict(picks=picks, final=shape, reason=reason)
    resolve(rows, output)
    return output


def signature():
    files = [
        SPLIT,
        engine.OFFERS,
        selection.RULES,
        selection.MODEL,
        PRED,
        engine.challenge.SYNTH,
        CACHE / "canopy-items.json",
        __file__,
        engine.sample.__file__,
        engine.fit.lines.__file__,
    ]
    return {str(f): digest(f) for f in files}


def main():
    verify()
    bank = read(engine.OFFERS)
    for k, h in bank["files"].items():
        if digest(k) != h:
            raise ValueError(k)
    _, t = selection.load()
    output = predict(bank["rows"], t)
    seal(PRED, output)
    seal(LOCK, dict(threshold=t, files=signature()))
    print(digest(PRED), Counter(r["reason"] for r in output.values()))


if __name__ == "__main__":
    main()

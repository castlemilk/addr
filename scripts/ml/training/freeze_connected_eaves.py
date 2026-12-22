"""Seal every variant before linking to the archived per-roof human scores."""

from pathlib import Path

from shapely.geometry import mapping

from .. import roof_connected_route as engine
from . import judge_whole_eaves as grade
from . import protect_eave_realign as corners
from . import refit_connected_eaves as refit
from .reserve_connected_eaves import OUT, WORK, digest, previous, save

select = refit.init
first = select.prep.first
source = first.source
LOCK = OUT / "lock.json"
PRED = WORK / "outputs.json"
GROUPS = ["local", "unseen", "confirmation"]


def evaluate(group, rows, cfg, models):
    options = select.choices(models, rows)
    support = (
        {it["code"]: (it["frame"], it["neighbours"]) for it in first.local()}
        if group == "local"
        else {}
    )
    result = []
    for (r, b), pair in zip(rows, options, strict=True):
        context = support.pop(r["code"]) if group == "local" else (None, [])
        item = engine.route(r, b, pair, cfg, *context)
        for key in ("shapes", "upper"):
            item[key] = {k: source.dump(q) for k, q in item[key].items()}
        for key in ("main", "seam"):
            item[key] = source.dump(item[key])
        item["lower"] = mapping(item["lower"])
        result.append(
            dict(item, code=r["code"], kind=r["kind"], g=r["g"], photo=r["photo"], fit=r["info"])
        )
    if support:
        raise ValueError("Local omissions")
    return result


def signature():
    return {
        str(f): digest(f)
        for f in [
            Path(__file__),
            Path(engine.__file__),
            Path(grade.__file__),
            Path(grade.scoring.__file__),
            Path(corners.__file__),
            Path(previous.__file__),
            refit.FIT,
            Path(refit.__file__),
            first.META,
            select.prep.META,
            PRED,
        ]
    }


def run():
    cfg, models = refit.verify()
    result = {}
    for group in GROUPS:
        rows = list(select.view(group))
        result[group] = evaluate(group, rows, cfg, models)
        print(group, len(rows), sum(r["status"] != "hold" for r in result[group]))
    return result


if __name__ == "__main__":
    if PRED.exists() or LOCK.exists():
        raise FileExistsError(PRED)
    save(PRED, run())
    save(LOCK, signature())
    print(digest(LOCK))

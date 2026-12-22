"""Make geometry decisions without receiving evaluation labels or address numbers."""

from pathlib import Path

from .. import roof_extent_repairs as extent
from . import fit_straight_runs as fit
from .fit_straight_runs import FIT, HISTORY, OLD, OUT, WORK, digest, model, read, save, src

REG = OLD.parent / "eave-fascia" / "registration.json"
BASE = HISTORY / "bounded.json"
OUTPUT = WORK / "outputs.json"
LOCK = OUT / "lock.json"


def inputs():
    files = [
        Path(__file__),
        Path(fit.__file__),
        Path(src.__file__),
        FIT,
        BASE,
        REG,
        src.INPUT,
        *[Path(m.__file__) for m in [model, model.material, model.fit, extent]],
        *[
            Path(__file__).parent / (name + ".py")
            for name in (
                "judge_straight_runs",
                "protect_eave_realign",
                "judge_whole_eaves",
                "score_eave_routing",
            )
        ],
    ]
    return {str(path): digest(path) for path in files}


def infer():
    for path, h in read(FIT)["files"].items():
        if digest(Path(path)) != h:
            raise ValueError(path)
    prior = read(BASE)
    cases = src.observations()
    reg = read(REG)
    price = read(FIT)["price"]
    for group in ("local", "check"):
        for r, prev in zip(cases[group], prior[group], strict=True):
            if any(r[key] != prev[key] for key in ("code", "kind", "g", "photo")):
                raise ValueError("unpaired input")
            from_first, g, d = src.load_case(r)
            frame = None
            if group == "local":
                p = src.source.poly(prev["shapes"]["after"])
                frame = extent.capture(reg[r["code"]])
                if digest(Path(r["photo"]["path"])) != r["photo"]["sha256"]:
                    raise ValueError("image drift")
            else:
                # Same initial locator given to both surface decoders.
                p = from_first
            shapes, status = model.predict(p, g, d, price, frame)
            if any(
                not z.is_valid or z.is_empty or z.geom_type != "Polygon" for z in shapes.values()
            ):
                raise ValueError("Invalid drawing " + r["code"])
            if (shapes["primary"] - shapes["full"]).area * g * g > 0.0001:
                raise ValueError("Level extends outside footprint")
            yield dict(
                group=group,
                code=r["code"],
                kind=r["kind"],
                photo=r["photo"],
                g=g,
                status=status,
                shapes={key: src.source.dump(q) for key, q in shapes.items()},
            )


def replay():
    src.init()
    fit.verify()
    check = read(LOCK)
    if check["files"] != inputs() or check["predictions"] != digest(OUTPUT):
        raise ValueError("Lock changed")
    import json

    rows = json.loads(json.dumps(list(infer())))
    if rows != read(OUTPUT):
        raise ValueError("Drawing replay failed")
    print("Matched", len(rows), "outputs")


def main():
    src.init()
    fit.verify()
    files = inputs()
    rows = list(infer())
    if len(rows) != 208 or inputs() != files:
        raise ValueError("Incomplete or changed")
    save(OUTPUT, rows)
    save(
        LOCK,
        dict(predictions=digest(OUTPUT), files=files, rows=len(rows), price=read(FIT)["price"]),
    )
    print("Sealed", len(rows))


if __name__ == "__main__":
    main()

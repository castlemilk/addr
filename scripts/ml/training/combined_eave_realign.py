"""Combine eave corrections with the independent view before opening either judge."""

from pathlib import Path

from . import locate_eave_realign as centre
from . import surfaces_eave_realign as masks
from .reserve_eave_realign import OUT, WORK, check, digest, read, save, source

PRED = WORK / "joint.json"
LOCK = OUT / "joint-lock.json"


def combine(edge, soft, level):
    if any(
        any(t[k] != edge[k] for k in ("code", "kind", "image", "g"))
        or t["shapes"]["before"] != edge["shapes"]["before"]
        for t in (soft, level)
    ):
        raise ValueError("Unpaired aerial")
    p = source.poly(edge["shapes"]["before"])
    s = soft["shapes"]
    if edge["kind"] == "upper":
        result = dict(
            before=p, centre=source.poly(s["main"]), layered=source.poly(level["shapes"]["main"])
        )
        status = "upper only"
    else:
        side = source.poly(edge["shapes"]["protected"])
        trial = source.poly(s["after"])
        raw = source.poly(s["proposal"])
        extent = source.poly(s["perimeter"])
        # Keep strong corners. No automatic movement between two image frames.
        after = p
        status = "keep"
        if not side.equals(p):
            cut = p - side
            support = (cut - extent).area / max(cut.area, 1e-10)
            if support >= 0.65:
                status = "verified side"
                after = side
            else:
                status = "side disputed"
        elif not trial.equals(p):
            status = "recess"
            after = trial
        elif edge["status"] == "check camera":
            status = "check capture"
        if (after - p).area * edge["g"] ** 2 > 0.01:
            raise ValueError("Added material")
        result = dict(
            before=p,
            registered=source.poly(s["registered"]),
            perimeter=extent,
            proposal=raw,
            selected=trial,
            after=after,
        )
    return dict(
        code=edge["code"],
        kind=edge["kind"],
        image=edge["image"],
        g=edge["g"],
        status=status,
        score=soft["score"],
        shapes={k: source.dump(v) for k, v in result.items()},
    )


def signature():
    return {
        str(p): digest(p)
        for p in (
            Path(__file__),
            PRED,
            masks.LOCK,
            centre.LOCK,
            masks.start.LOCK,
            Path(masks.grade.__file__),
            Path(masks.grade.scoring.__file__),
        )
    }


def run():
    check()
    for module in (masks.start, centre, masks):
        if module.signature() != read(module.LOCK):
            raise ValueError("Input mismatch")
    a, b, c = [read(mod.PRED) for mod in (masks.start, centre, masks)]
    return {k: [combine(*row) for row in zip(a[k], b[k], c[k], strict=True)] for k in a}


if __name__ == "__main__":
    save(PRED, run())
    save(LOCK, signature())
    print("sealed", digest(LOCK))

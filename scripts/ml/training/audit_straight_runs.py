"""Rebuild from Vicmap RGB and the original locator. Keep straight proposals separate from edits."""

from pathlib import Path

import numpy as np

from . import audit_local_returns as earlier
from . import replay_straight_runs as retained
from . import run_straight_runs as run
from .fit_straight_runs import FIT, OUT, digest, model, read, save, src

CERT = OUT / "replay.json"


class Predictor:
    """Review-only engine. footprint is the conservative result. The drawing is a separate proposal."""

    def __init__(self):
        if run.inputs() != read(run.LOCK)["files"]:
            raise ValueError("Changed model")
        self.engine = earlier.Predictor()
        self.price = read(FIT)["price"]

    def apply(self, items):
        """Accept p (source pixel polygon), g (m per pixel), rgb (uint8) and optional frame polygon."""
        from itertools import tee

        # Keep only one inference batch in memory for single-pass iterators.
        frames, items_copy = tee(items)
        raw = (
            dict(p=r["p"], g=r["g"], rgb=r["rgb"], code="", photo={}, kind="input")
            for r in items_copy
        )
        for item, (row, d) in zip(frames, src.batch(self.engine.net, raw), strict=True):
            p, g = src.source.poly(row["p"]), row["g"]
            options = earlier.prep.model.candidates(p, g, d)
            variants, _ = earlier.final.guard.predict(p, g, d, options, self.engine.margin)
            original = variants["after"]
            shapes, reason = model.predict(original, g, d, self.price, item.get("frame"))
            yield dict(
                footprint=model.clean(original, g),
                draft=shapes["full"],
                draft_primary=shapes["primary"],
                trial_reason=reason,
                review_only=True,
            )


def verify():
    engine = Predictor()
    expected = read(retained.PRED)
    proposals = [r for r in read(run.OUTPUT) if r["group"] == "local"]
    inputs = list(src.cases("local"))
    error = 0.0
    if len(inputs) != 190:
        raise ValueError("Expected all rooftops")
    for r, s, t, out in zip(inputs, expected, proposals, engine.apply(iter(inputs)), strict=True):
        if r["code"] != s["code"] or s["code"] != t["code"] or out["trial_reason"] != t["status"]:
            raise ValueError(r["code"])
        for k, v in {
            "footprint": s["shapes"]["after"],
            "draft": t["shapes"]["full"],
            "draft_primary": t["shapes"]["primary"],
        }.items():
            delta = (out[k] ^ src.source.poly(v)).area * r["g"] ** 2
            if not np.isfinite(delta) or delta > 0.0001:
                raise ValueError((k, r["code"], delta))
            error = max(error, delta)
    return dict(
        n=len(inputs),
        maxDifferenceM2=error,
        files={
            str(f): digest(f)
            for f in (
                Path(__file__),
                run.OUTPUT,
                run.LOCK,
                retained.SEAL,
                retained.RET,
                retained.PRED,
                src.trainer.FIT,
            )
        },
    )


if __name__ == "__main__":
    result = verify()
    if CERT.exists():
        if read(CERT) != result:
            raise ValueError("Geometry changed")
    else:
        save(CERT, result)
    print(
        "Vicmap RGB to final geometry", result["n"], "peak area change", result["maxDifferenceM2"]
    )

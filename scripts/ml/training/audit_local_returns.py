"""Reproduce local masks from RGB and inference-only inputs and compare the whole release."""

import json
from pathlib import Path

import numpy as np

from . import bound_local_returns as final
from . import inputs_local_returns as inp
from . import prepare_local_returns as prep
from . import result_local_returns as score
from .reserve_local_returns import OUT, check, digest, read, save

CERT = OUT / "replay.json"


class Predictor:
    def __init__(self):
        inp.init()
        self.net = inp.trainer.load()
        self.margin = read(final.LOCK)["margin"]

    def apply(self, items):
        """Each item has a previous footprint p in source pixels, g in m/px and an RGB array."""
        raw = (
            dict(p=r["p"], g=r["g"], rgb=r["rgb"], code="", photo={}, kind="input") for r in items
        )
        for row, d in inp.batch(self.net, raw):
            p, g = inp.source.poly(row["p"]), row["g"]
            options = prep.model.candidates(p, g, d)
            variants, status = final.guard.predict(p, g, d, options, self.margin)
            yield dict(
                footprint=variants["after"],
                variants=variants,
                primary=options["primary"],
                status=status,
            )


def audit():
    check()
    if read(final.LOCK)["files"] != final.signature():
        raise ValueError("Modified engine")
    if json.loads(json.dumps(score.evaluate())) != read(score.DETAIL):
        raise ValueError("Changed scores")
    if final.previous.summary(read(score.DETAIL)) != read(score.REPORT)["groups"]:
        raise ValueError("Metric drift")
    engine = Predictor()
    snapshots = read(final.PRED)
    cases = 0
    peak = 0.0
    for group in ["local", "check"]:
        inputs = list(inp.cases(group))
        for x, r, pred in zip(inputs, snapshots[group], engine.apply(inputs), strict=True):
            if (x["code"], x["kind"], x["photo"], x["g"]) != (
                r["code"],
                r["kind"],
                r["photo"],
                r["g"],
            ) or pred["status"] != r["status"]:
                raise ValueError("Mismatched input")
            outputs = dict(**pred["variants"], primary=pred["primary"])
            saved = dict(**r["shapes"], primary=r["primary"])
            for name, q in outputs.items():
                delta = (q ^ inp.source.poly(saved[name])).area * r["g"] ** 2
                if not np.isfinite(delta) or delta > 0.0001:
                    raise ValueError((name, r["code"], delta))
                peak = max(delta, peak)
            cases += 1
        print("replayed", group, len(inputs), peak)
    return dict(
        total=cases,
        maxDifferenceM2=peak,
        files={str(f): digest(f) for f in [Path(__file__), score.REPORT, final.LOCK]},
    )


if __name__ == "__main__":
    outcome = audit()
    if CERT.exists():
        if read(CERT) != outcome:
            raise ValueError("Replay drift")
    else:
        save(CERT, outcome)

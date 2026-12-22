"""Compare both nets under the same artificial initial masks, before applying the guard."""

from pathlib import Path

import numpy as np
from shapely.geometry import shape

from . import inputs_local_returns as inp
from . import result_local_returns as result
from .reserve_local_returns import OUT, digest, read, save

REPORT = OUT / "surfaces.json"


def evaluate():
    inp.init()
    rows = inp.observations()["check"]
    if digest(result.DETAIL) != read(result.REPORT)["files"][str(result.DETAIL)]:
        raise ValueError("Changed scoring")
    labels = read(inp.trainer.LABELS)["rows"]
    reference = [labels[r["code"]] for r in rows]
    if any(z["role"] != "check" for z in reference):
        raise ValueError("Scored views only")
    new = [inp.load_case(r)[2] for r in rows]
    inputs = [(d["image"], d["prior"]) for d in new]
    prev = inp.fit.m.fields(inp.trainer.parent.load(), inputs)
    groups = {}
    for r, mark, d, old in zip(rows, reference, new, prev, strict=True):
        out = {}
        for i, k in enumerate(["full", "primary"]):
            truth = (
                inp.fit.m.mask(inp.fit.m.warp(shape(mark[k]), d["matrix"]), d["prior"].shape) > 0
            )

            def overlap(prob, truth=truth):
                z = prob > 0.5
                return float((truth & z).sum() / (truth | z).sum())

            out[k] = [overlap(old[:, :, i]), overlap(d["field"][:, :, i])]
        groups.setdefault(r["kind"], {})[r["code"]] = out
    means = {
        k: {
            name: np.mean([t[name] for t in records.values()], axis=0).tolist()
            for name in ("full", "primary")
        }
        for k, records in groups.items()
    }
    print(means)
    save(
        REPORT,
        dict(
            files={
                str(f): digest(f)
                for f in (
                    Path(__file__),
                    inp.INPUT,
                    result.REPORT,
                    inp.trainer.FIT,
                    inp.trainer.parent.FIT,
                )
            },
            groups=groups,
            mean=means,
            meaning="Unrouted mask IoU at 0.5, same RGB and same 144 pixel aligned locator on both networks. AI targets and simulated starting masks only.",
        ),
    )


if __name__ == "__main__":
    evaluate()

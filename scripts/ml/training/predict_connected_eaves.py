"""Offline single-source inference and end-to-end crop replay. No keys, numbers or edits as features."""

import numpy as np

from .. import roof_connected_repair as engines
from . import endpoint_connected_eaves as final
from . import reconcile_connected_eaves as end
from . import refit_connected_eaves as train
from .reserve_connected_eaves import read

first = end.prior.first
inputs = first.first
source = first.source


class Predictor:
    def __init__(self):
        self.config, self.rank = train.verify()
        if final.previous.setting() is not None:
            raise ValueError("Unexpected margin")
        self.forest, self.threshold = end.prior.angle.model()
        self.net = inputs.trainer.load()

    def run(self, items):
        """Accept RGB, metres per pixel and seed polygon, optionally same-grid neighbours and capture frame."""
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            records = [
                dict(
                    p=i["p"],
                    g=i["g"],
                    rgb=i["rgb"],
                    frame=i.get("frame"),
                    neighbours=i.get("neighbours", []),
                    photo={},
                    code="input",
                    kind="inference",
                )
                for i in batch
            ]
            primary = list(inputs.proposals(self.net, records, None))
            variants = [
                (r, first.select.prep.observe(r["p"], i["rgb"], r["g"]))
                for r, i in zip(primary, batch, strict=True)
            ]
            choices = first.select.choices(self.rank, variants)
            for (r, b), pair, context in zip(variants, choices, batch, strict=True):
                frame, others = context.get("frame"), context.get("neighbours", [])
                result = first.engine.route(r, b, pair, self.config, frame, others)
                packet = dict(
                    g=r["g"],
                    shapes={k: source.dump(v) for k, v in result["shapes"].items()},
                    fit=r["info"],
                    status=result["status"],
                )
                q, reason, _ = engines.repair(
                    packet, context["rgb"], self.forest, self.threshold, frame, others
                )
                context_frame = (frame, [n for n in others if not engines.same_extent(r["p"], n)])
                if reason == "corner":
                    q = final.model.tie(r["p"], q, r["g"], r["info"]["axes"], *context_frame)
                upper = result["upper"]["after"]
                main, low = first.select.partition(q, upper if not r["p"].equals(upper) else None)
                yield dict(footprint=q, main=main, lower=low, diagnostics=result, status=reason)


def replay():
    import torch

    inputs.initialize()
    torch.set_num_threads(3)
    context = list(inputs.local())
    cases = final.merge()["local"]
    saved = read(first.PRED)["local"]
    predictor = Predictor()
    peak = 0.0
    for item, r, a, actual in zip(context, cases, saved, predictor.run(context), strict=True):
        if r["code"] != item["code"] or r["status"] != actual["status"]:
            raise ValueError(("Route", r["code"]))
        compare = [(actual["footprint"], r["shapes"]["after"]), (actual["main"], r["main"])]
        compare.extend((actual["diagnostics"]["shapes"][k], d) for k, d in a["shapes"].items())
        for q, arr in compare:
            diff = (q ^ source.poly(arr)).area * item["g"] ** 2
            if diff > 1.0e-4 or not np.isfinite(diff):
                raise ValueError(("Replay", r["code"], diff))
            peak = max(peak, diff)
    return dict(reproduced=len(context), maxDifferenceM2=peak)


if __name__ == "__main__":
    print(replay())

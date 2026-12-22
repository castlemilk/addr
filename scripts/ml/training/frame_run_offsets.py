"""Lock the independent photo and residual-map decisions, then assess each in its own frame."""

import pickle
import sys

from . import predict_run_offsets as baseline
from . import separate_run_offsets as model
from .reserve_run_offsets import CACHE, OUT, WORK, digest, read, seal

PRED = WORK / "split-output.json"
LOCK = OUT / "frame-lock.json"
TABLE = OUT / "paired.json"
ITEMS = WORK / "paired.json"


def signature():
    return {
        str(k): digest(k)
        for k in [model.RULE, baseline.PRED, baseline.LOCK, PRED, model.MODEL, __file__]
    }


def apply(bank, control, network):
    rows = bank["rows"]
    model.scores(network, list(rows.values()))
    outputs = {}
    for layer in ("map", "photo"):
        layerOut = {}
        for k, r in rows.items():
            index, reason = model.decide(r, control[layer]["rule"]["threshold"], layer)
            layerOut[k] = dict(
                picks=dict(final=index),
                reason=reason,
                final=r["start"] if index is None else r["choices"][index]["shape"],
            )
        baseline.resolve(rows, layerOut)
        outputs[layer] = layerOut
    previous = read(baseline.PRED)
    pairs = {}
    for k, r in rows.items():
        rec = outputs["map"][k]
        rec["picks"]["photo"] = outputs["photo"][k]["picks"]["final"]
        rec["picks"]["trial"] = previous[k]["picks"]["final"]
        rec["picks"].update(
            {tag: previous[k]["picks"][tag] for tag in ("rigid", "connected", "independent")}
        )
        rec["photoReason"] = outputs["photo"][k]["reason"]
        rec["votes"] = [
            dict(map=o["map"], photo=o["photo"], veto=model.veto(r, o)) for o in r["choices"]
        ]
        pairs[k] = rec
    return pairs


def main():
    if read(baseline.LOCK)["files"] != baseline.signature():
        raise ValueError("Unexpected parent")
    rules = read(model.RULE)
    for f, h in rules["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    bank = read(baseline.engine.OFFERS)
    results = apply(bank, rules, pickle.loads(model.MODEL.read_bytes()))
    seal(PRED, results)
    seal(LOCK, dict(files=signature()))
    print(digest(PRED))


def grade():
    from . import judge_run_offsets as judge

    if read(LOCK)["files"] != signature() or read(baseline.LOCK)["files"] != baseline.signature():
        raise ValueError("Lock")
    trial = read(judge.ITEMS)
    if digest(judge.ITEMS) != read(judge.REPORT)["items"]:
        raise ValueError("Earlier grade")
    answers = read(PRED)
    rows = read(baseline.engine.OFFERS)["rows"]
    records, metrics = judge.evaluate(
        answers, rows, read(CACHE / "canopy-items.json"), read(baseline.engine.challenge.SYNTH)
    )
    for k, r in records.items():
        if r["values"]["trial"] != trial[k]["values"]["final"]:
            raise ValueError("Unpaired")
        r["photoReason"] = answers[k]["photoReason"]
    counts = {
        k: [j for j, r in records.items() if r["group"] == k and r["values"]["final"]["changed"]]
        for k in ("edited", "accepted", "previous", "external", "challenge")
    }
    seal(ITEMS, records)
    seal(
        TABLE,
        dict(
            lock=digest(LOCK),
            items=digest(ITEMS),
            judge=digest(judge.__file__),
            stats=metrics,
            changed=counts,
        ),
    )
    for k in (
        "edited",
        "accepted",
        "target",
        "edited_alt",
        "accepted_alt",
        "damaged",
        "intact",
        "shift",
        "pair",
        "mixed",
        "one",
    ):
        print(
            k,
            [
                (stage, z["misses"], round(z["iou"], 4), z["falseAdd"], z["falseCut"], z["changed"])
                for stage, z in metrics[k].items()
                if stage in ("final", "photo")
            ],
        )
    print(counts)


if __name__ == "__main__":
    if "judge" in sys.argv:
        grade()
    else:
        main()

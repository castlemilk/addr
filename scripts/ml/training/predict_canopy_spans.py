"""Select from unchanged native starts, then resolve peer conflicts before scoring."""

import pickle
from collections import Counter
from pathlib import Path

from . import collect_canopy_spans as collect
from . import judge_level_contours as score
from . import judge_whole_eaves as whole
from . import predict_run_offsets as collision
from . import score_eave_routing as metrics
from . import train_canopy_spans as tr
from .reserve_canopy_spans import INPUT, OUT, WORK, confirm, files, read, seal, verify

PRED = WORK / "predictions.json"
LOCK = OUT / "predictions-lock.json"


def check():
    verify()
    for f in [tr.RULE, *[collect.record(mode) for mode in ("fit", "local", "archive")]]:
        confirm(read(f)["files"])


def signature():
    return files(
        PRED,
        INPUT,
        tr.RULE,
        collect.record("local"),
        collect.record("archive"),
        __file__,
        Path(__file__).with_name("judge_canopy_spans.py"),
        collision.__file__,
        score.__file__,
        whole.__file__,
        metrics.__file__,
    )


def choose(rows, nets, plans):
    ranked = {key: tr.rank(n, rows) for key, n in nets.items()}
    results = {}
    for i, row in enumerate(rows):
        case = row["key"] + "/" + row["mode"]
        choices = {}
        reasons = {}
        peaks = {}
        for key, net in nets.items():
            order = ranked[key][i]
            peaks[key] = order[:5]
            threshold = plans[key]["chosen"]["threshold"]
            action, why = tr.decide(row, order, threshold, net["photo"])
            choices[key] = action
            reasons[key] = why
            if key == "combined":
                choices["top"] = order[0]["index"] if order else None
        if case in results:
            raise ValueError("Repeated case")
        results[case] = dict(
            key=row["key"],
            mode=row["mode"],
            role=row["role"],
            ranks=peaks,
            reasons=reasons,
            picks=choices,
            drawings={
                s: row["start"] if j is None else row["options"][j]["shape"]
                for s, j in choices.items()
            },
        )
    return results


def predict():
    check()
    rows = read(INPUT)["rows"]
    nets = pickle.loads(tr.WEIGHTS.read_bytes())
    plans = read(tr.RULE)["models"]
    results = {}
    for key in ("local", "archive"):
        bank = [
            {k: r[k] for k in ("key", "mode", "role", "start", "options")}
            for r in read(collect.bank(key))
        ]
        results[key] = choose(bank, nets, plans)
    local = {z["key"]: z for z in results["local"].values()}
    assert rows.keys() == local.keys()
    for method in ("geometry", "combined", "top"):
        edits = {
            k: dict(final=r["drawings"][method], reason="", picks=dict(final=r["picks"][method]))
            for k, r in local.items()
        }
        collision.resolve(rows, edits)
        for k, z in edits.items():
            if z["reason"]:
                local[k]["reasons"][method] = z["reason"]
                local[k]["drawings"][method] = z["final"]
                local[k]["picks"][method] = None
    return results


def main():
    output = predict()
    seal(PRED, output)
    seal(LOCK, dict(files=signature()))
    print(Counter(v["reasons"]["combined"] for v in output["local"].values()))


if __name__ == "__main__":
    main()

"""Choose in the map frame. Independent image shifts never modify either map or labels."""

import pickle
from collections import Counter

import numpy as np

from . import collect_eave_context as dev
from . import compare_eave_context as pair
from . import embed_eave_context as emb
from . import judge_level_contours as scoring
from . import judge_whole_eaves as whole
from . import offer_eave_context as offer
from . import predict_run_offsets as joint
from . import score_eave_routing as metrics
from . import train_eave_context as train
from .reserve_eave_context import INPUT, OUT, SPLIT, WORK, confirm, files, read, seal, verify

PRED = WORK / "predictions.json"
LOCK = OUT / "predictions-lock.json"


def signature():
    return files(
        __file__,
        PRED,
        SPLIT,
        INPUT,
        offer.MANIFEST,
        train.RULES,
        pair.RULE,
        pair.extra.RESULT,
        dev.MANIFEST,
        emb.RECORD,
        scoring.__file__,
        whole.__file__,
        metrics.__file__,
        joint.__file__,
        OUT / "plan.md",
        scoring.__file__.replace("judge_level_contours", "judge_eave_context"),
    )


def choose(rows, bank, nets, rules, second, policy):
    if bank.keys() != rows.keys() or any(z["names"] != rules["names"] for z in bank.values()):
        raise ValueError("Different features")
    boundaries = np.cumsum([len(z["offers"]) for z in bank.values()])[:-1]
    proposals = {}
    for key in train.HEADS:
        x = np.concatenate([train.matrix(z, key) for z in bank.values()])
        y = nets[key].predict(x)
        proposals[key] = dict(zip(bank, np.split(y, boundaries), strict=True))
    proposals["paired"] = dict(zip(bank, pair.scores(second, list(bank.values())), strict=True))
    records = {}
    stages = [*train.HEADS, "paired", "original", "first", "final"]
    for k, r in bank.items():
        blocked = np.array([bool(o["block"]) for o in r["offers"]], bool)
        route = train.routes(r)
        name = policy["best"].get(route, "unregistered")
        choices = {}
        log = {}
        for key in train.HEADS:
            scores = proposals[key][k]
            order = train.ranked(r, scores, blocked)
            idx = order[0] if order else None
            limit = rules["stats"][key].get(route, {}).get("limit", 2.0)
            score = round(float(scores[idx]), 7) if idx is not None else None
            choices[key] = idx if idx is not None and score >= limit else None
            log[key] = dict(best=idx, score=score, limit=limit)
            if key == name:
                choices["first"] = idx
                ranking = order
        choices["original"] = choices[rules["best"].get(route, "unregistered")]
        scores = proposals["paired"][k]
        order, action = pair.rank(r, scores, blocked)
        idx = order[0] if order else None
        cutoff = policy["challenge"].get(route, {}).get("limits", {}).get(action, 2.0)
        val = float(scores[idx]) if idx is not None else None
        choices["paired"] = idx if val is not None and val >= cutoff else None
        log["paired"] = dict(best=idx, score=val, limit=cutoff, action=action)
        if name == "paired":
            choices["first"] = idx
            ranking = order
        choices["final"] = choices[name]
        reason = (
            "no eligible move"
            if choices["first"] is None
            else ("retained" if choices["final"] is not None else "calibration veto")
        )
        records[k] = dict(
            picks=choices,
            top=log,
            route=route,
            model=name,
            reason=reason,
            ranking=ranking,
            layers=r["layers"],
            alignment=r["alignment"],
            count=len(r["offers"]),
            blocked=int(blocked.sum()),
            eligible=len(ranking),
        )
    for key in stages:
        pending = {}
        for k, r in records.items():
            idx = r["picks"][key]
            pending[k] = dict(
                picks=dict(final=idx),
                final=rows[k]["start"] if idx is None else bank[k]["offers"][idx]["shape"],
                reason=r["reason"],
            )
        joint.resolve(rows, pending)
        for k, r in records.items():
            r["picks"][key] = pending[k]["picks"]["final"]
            r[key] = pending[k]["final"]
            if key == "final":
                r["reason"] = pending[k]["reason"]
    return records


def load():
    verify()
    for path in (
        emb.RECORD,
        offer.MANIFEST,
        dev.MANIFEST,
        train.RULES,
        pair.RULE,
        pair.extra.RESULT,
    ):
        confirm(read(path)["files"])
    return (
        read(INPUT)["rows"],
        pickle.loads(offer.CACHE.read_bytes()),
        pickle.loads(train.MODEL.read_bytes()),
        read(train.RULES),
        pickle.loads(pair.PAIR.read_bytes()),
        read(pair.RULE),
    )


def main():
    out = choose(*load())
    seal(PRED, out)
    seal(LOCK, dict(files=signature()))
    print(len(out), Counter(z["reason"] for z in out.values()))


if __name__ == "__main__":
    main()

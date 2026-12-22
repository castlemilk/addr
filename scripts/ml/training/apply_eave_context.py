"""One score per supported operation. Block proposals from a different input revision."""

import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely import Polygon

from . import family_eave_context as family
from . import offer_eave_context as offer
from . import packet_eave_pivots as prior
from . import panel_eave_context as panel
from . import predict_eave_context as pred
from .reserve_eave_context import BANKS, INPUT, OUT, WORK, base, confirm, files, read, seal, verify

PRED = WORK / "typed.json"
LOCK = OUT / "typed-lock.json"


def signature():
    return files(
        __file__,
        PRED,
        INPUT,
        family.RULE,
        panel.MANIFEST,
        pred.LOCK,
        prior.EXTRA,
        prior.INPUT,
        Path(__file__).with_name("assess_eave_context.py"),
    )


def archives(rows):
    starts = read(prior.INPUT)["rows"] | read(prior.EXTRA)
    stash = defaultdict(dict)
    stale = []
    for f in [base.WORK / "options.pkl", base.parent.WORK / "proposals.pkl"]:
        if f not in BANKS:
            raise ValueError(f)
        for k, os in pickle.loads(f.read_bytes()).items():
            if k not in rows:
                continue
            if f.name == "proposals.pkl" and (
                k not in starts or rows[k]["start"] != starts[k]["start"]
            ):
                stale.append(k)
                continue
            for o in os:
                if o["kind"] in family.CONTEXT:
                    continue
                stash[k][(o["kind"], Polygon(*o["shape"]).wkb)] = o["x"]
    return stash, stale


def vectors(rows, bank, contracts):
    archived, stale = archives(rows)
    groups = defaultdict(list)
    refused = Counter()
    for k, r in bank.items():
        ok = family.trial.eligible(r)
        for j, o in enumerate(r["offers"]):
            kind = o["kind"]
            if kind not in contracts:
                refused["unsupported operation"] += 1
                continue
            if not ok[j] or o["block"]:
                refused[o["block"] or "outside range"] += 1
                continue
            schema = contracts[kind]["names"]
            if kind in family.CONTEXT:
                if r["names"] != schema:
                    raise ValueError("Context columns")
                x = r["x"][j]
            else:
                raw = archived[k].get((kind, Polygon(*o["shape"]).wkb))
                if raw is None:
                    if k not in stale:
                        raise ValueError("No matching proposal")
                    refused["superseded"] += 1
                    continue
                if sorted(raw) != schema:
                    raise ValueError(kind)
                x = [raw[col] for col in schema]
            groups[kind].append((k, j, x))
    return groups, dict(refused), stale


def replay():
    verify()
    for f in [pred.LOCK, panel.MANIFEST, family.RULE]:
        confirm(read(f)["files"])
    rules = read(family.RULE)["info"]
    bank = pickle.loads(offer.CACHE.read_bytes()) | pickle.loads(panel.CACHE.read_bytes())
    rows = read(INPUT)["rows"] | panel.panel()[0]
    nets = pickle.loads(family.WEIGHTS.read_bytes())
    if bank.keys() != rows.keys() or rules.keys() != nets.keys():
        raise ValueError("Missing case or model")
    groups, refused, stale = vectors(rows, bank, rules)
    choices = defaultdict(list)
    for name, entries in groups.items():
        x = np.asarray([row[2] for row in entries], dtype="f")
        if not np.isfinite(x).all():
            raise ValueError(name)
        limit = rules[name]["limit"]
        for (k, j, _), score in zip(entries, nets[name].predict(x), strict=True):
            choices[k].append((float(score) - limit, float(score), name, j))
    out = {}
    for k, r in rows.items():
        options = sorted(choices[k], reverse=True)
        margin, score, kind, idx = options[0] if options else (-2.0, 0.0, None, None)
        pick = idx if margin >= 0 else None
        out[k] = dict(
            final=r["start"] if pick is None else bank[k]["offers"][pick]["shape"],
            picks=dict(final=pick),
            operation=kind,
            margin=round(margin, 7),
            score=round(score, 7),
            reason="withheld" if pick is None else "selected",
            eligible=len(options),
        )
    pred.joint.resolve(rows, out)
    return dict(rows=out, refused=refused, superseded=stale)


def main():
    packet = replay()
    seal(PRED, packet)
    seal(LOCK, dict(files=signature()))
    print(
        len(packet["rows"]),
        packet["refused"],
        len(packet["superseded"]),
        Counter(x["reason"] for x in packet["rows"].values()),
    )


if __name__ == "__main__":
    main()

"""Lock and evaluate the local bridge. Older routes are unavailable to selection."""

import csv
import io
import pickle
import sys
from collections import Counter, defaultdict

from shapely import Polygon
from shapely.affinity import translate

from . import (
    extend_eave_bearings as past,
)
from . import (
    local_eave_bearings as fit,
)
from . import (
    results_eave_bearings as prev,
)
from .data_level_contours import dump
from .offer_run_offsets import safety
from .reserve_eave_bearings import INPUT, OUT, WORK, confirm, digest, files, read, seal

LOCK = OUT / "bridge-lock.json"
BANK = WORK / "bridges.pkl"
PRED = WORK / "bridge-output.json"
REPORT = OUT / "results.json"
DETAIL = WORK / "final.json"
CSV = OUT / "items-final.csv"


def signature():
    return files(INPUT, past.LOCK, fit.RULE, PRED, BANK, __file__, fit.EXTRA, fit.GOLD)


def inputs():
    return read(INPUT)["rows"] | read(past.test.EXTRA) | read(fit.EXTRA)


def predict():
    past.prior.check()
    confirm(read(past.LOCK)["files"])
    confirm(read(fit.RULE)["files"])
    rows = inputs()
    rule = read(fit.RULE)
    model = pickle.loads(fit.MODEL.read_bytes())
    bank = {}
    for k, r in rows.items():
        p = Polygon(*r["start"])
        g = r["g"]
        peers = [translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in r["peers"]]
        bank[k] = [
            dict(kind="bridge", shape=dump(q), x=x, block=safety(p, q, g, peers))
            for q, x in fit.bridge.offers(p, g)
        ]
    fit.corner.rate([dict(offers=z) for z in bank.values()], rule["names"], model)
    out = {}
    for k, r in rows.items():
        os = bank[k]
        best = max(range(len(os)), key=lambda j: os[j]["score"], default=None)
        reason = "no bridge"
        if best is not None:
            o = os[best]
            reason = o["block"] or (
                "low support" if o["score"] < rule["criteria"]["threshold"] else ""
            )
        ix = None if reason else best
        out[k] = dict(
            picks=dict(learned=best, final=ix),
            final=r["start"] if ix is None else os[ix]["shape"],
            scores=[[o["score"], o["risk"]] for o in os],
            reason=reason or "bridge",
        )
    past.prior.resolve(rows, out)
    if not BANK.exists():
        BANK.write_bytes(pickle.dumps(bank, protocol=5))
    if pickle.loads(BANK.read_bytes()) != bank:
        raise ValueError("Bridge drift")
    seal(PRED, out)
    seal(LOCK, dict(files=signature()))
    print(Counter(z["reason"] for z in out.values()))


def judge():
    lock = read(LOCK)["files"]
    confirm(lock)
    if lock != signature():
        raise ValueError("Drift")
    rows = inputs()
    outputs = read(PRED)
    bank = pickle.loads(BANK.read_bytes())
    labels = read(prev.first.LABELS) | read(past.test.GOLD) | read(fit.GOLD)
    earlier = read(prev.ITEMS)
    first = read(prev.first.DETAIL)
    assert rows.keys() == bank.keys() == labels.keys() == outputs.keys()
    groups = defaultdict(list)
    changes = []
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "id",
            "source",
            "group",
            "before IoU",
            "automatic IoU",
            "before gap m",
            "automatic gap m",
            "new false addition",
            "new false cut",
            "new contact",
            "before missing m2",
            "automatic missing m2",
            "before excess m2",
            "automatic excess m2",
            "decision",
            "closest option m",
            "closest option route",
            "outcome",
        ]
    )
    checked = {}
    for k, r in rows.items():
        record = prev.grade(r, outputs[k], bank[k], labels[k], rows)
        group = record["group"]
        stages = [("bridge", record)]
        if k in earlier:
            stages.append(("side", earlier[k]))
        if k in first:
            stages.append(("axes", first[k]))
        origin, z = min(stages, key=lambda x: x[1]["values"]["diagnostic"]["maxM"])
        record["bestRoute"] = origin
        if origin != "bridge":
            record["drawings"]["diagnostic"] = z["drawings"]["diagnostic"]
            record["values"]["diagnostic"] = z["values"]["diagnostic"]
            if "alternate" in record:
                record["alternate"]["diagnostic"] = z["alternate"]["diagnostic"]
        by = record["values"]
        b, t = by["before"], by["final"]
        if b["maxM"] > 0.35 and t["maxM"] > 0.35:
            if by["diagnostic"]["maxM"] <= 0.35:
                record["firstFailure"] = "draft only"
            elif k in first and first[k]["priorPasses"]:
                record["firstFailure"] = "older option only"
            else:
                record["firstFailure"] = "no passing option"
        if t["changed"]:
            changes.append(k)
        groups[group].append(record)
        if group in ("challenge", "external", "previous"):
            groups["other"].append(record)
        if "alternate" in record:
            groups[group + "_photo"].append(dict(values=record["alternate"]))
        if group in ("archive", "held"):
            groups["prior_" + ("clean" if record["mode"] == "intact" else "damage")].append(record)
        writer.writerow(
            [
                k,
                record["source"],
                group,
                b["iou"],
                t["iou"],
                b["maxM"],
                t["maxM"],
                t["falseAdd"],
                t["falseCut"],
                t["contact"],
                b["missing"],
                t["missing"],
                b["extra"],
                t["extra"],
                record["reason"],
                by["diagnostic"]["maxM"],
                origin,
                record["firstFailure"],
            ]
        )
        checked[k] = record
    stats = {k: prev.judge.summarize(batch) for k, batch in groups.items()}
    seal(DETAIL, checked)
    if not CSV.exists():
        CSV.write_bytes(table.getvalue().encode())
    if CSV.read_bytes() != table.getvalue().encode():
        raise ValueError("Table changed")
    failures = Counter(z["firstFailure"] for z in groups["edited"])
    seal(
        REPORT,
        dict(
            stats=stats,
            changes=changes,
            failures=failures,
            items=digest(DETAIL),
            csv=digest(CSV),
            lock=digest(LOCK),
        ),
    )
    print(failures, [k for k in changes if k.isdigit()])
    for k in [
        "edited",
        "accepted",
        "other",
        "prior_clean",
        "prior_damage",
        "new",
        "curve_canopy",
        "curve_setback",
        "uneven_gap",
        "uneven_recess",
    ]:
        print(
            k,
            [
                (n, z["misses"], z["falseAdd"], z["falseCut"], z["changed"], z["iou"])
                for n, z in stats[k].items()
                if n in ("before", "final")
            ],
        )


if __name__ == "__main__":
    if "--judge" in sys.argv:
        judge()
    else:
        predict()

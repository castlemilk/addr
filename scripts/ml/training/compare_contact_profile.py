"""Recheck the originals and freeze both heads before evaluating the larger archives."""

from collections import Counter
from pathlib import Path

import numpy as np
from shapely import from_wkb, from_wkt

from ..roof_contact_detector import gate, refined, route
from .backtest_contact import ARCHIVES, DIR, context
from .collect_contact_rows import load
from .measure_section_relief import relief_bank
from .score_contact_decision import SETS, measure, references, summarise, verify
from .section_contact_data import DEST, OUT, digest, read, write

METHODS = ("before", "photo", "initial", "safe", "after")
GROUPS = (*SETS, *ARCHIVES)


def blocks(tag):
    if tag in SETS:
        for g in SETS[tag]:
            data, x = load(g)
            z = relief_bank(g)
            for r in data:
                i = r.get("position")
                yield r, (x[i] if i is not None else None), (z[i] if i is not None else None)
    else:
        meta = read(DEST / (tag + "-data.json"))
        for t, check in meta["files"].items():
            path = DIR / (t + "-contact.json")
            if digest(path) != check:
                raise ValueError("Contact bank changed")
            for r in read(path):
                h = r.pop("relief")
                x = r.pop("features")
                yield (
                    r,
                    (np.array(x, dtype="f4") if x is not None else None),
                    (np.array(h, dtype="f4") if h is not None else None),
                )


def freeze(tag, w):
    saved = []
    for r, x, h in blocks(tag):
        t = dict(group=r["group"], uid=r["uid"], key=r["key"], tile=r["tile"], before=r["prior"])
        if x is not None:
            args = (from_wkt(r["p"]), r["edge"], r["ring"], r["j"], r["g"], r["prior"], x)
            args2 = dict(clearance=r["clearance"], complete=True)
            original = gate.decide(*args, h, w, **args2)
            new = route(*args, h, w, **args2)
            pic = gate.decide(*args, None, w, **args2)
            t.update(
                initial=original["pick"],
                safe=new["pick"],
                after=new["draft"] or new["pick"],
                photo=pic["pick"],
                action=new["action"],
                source=new["source"],
                score=new["score"],
            )
        else:
            t.update(
                initial=r["prior"],
                safe=r["prior"],
                after=r["prior"],
                photo=r["prior"],
                action="no candidate",
                source="none",
            )
        saved.append(t)
    f = DIR / (tag + "-selected.json")
    write(f, saved)
    return digest(f)


def labels(tag):
    if tag in SETS:
        for g in SETS[tag]:
            yield from references(g)
    else:
        root, jobs, _, _ = context(tag)
        for t, checks, *_ in jobs:
            path = root / (t + "-labels.json")
            frames = root / (t + "-inputs.json")
            if digest(path) != checks[2] or digest(frames) != checks[1]:
                raise ValueError("Bad reference")
            ns = read(frames)["neighbours"]
            for r in read(path):
                uid = r["uid"]
                yield r, [from_wkb(b) for k, b in ns[uid] if k != uid]


def compare(tag):
    selected = DIR / (tag + "-selected.json")
    data = read(DEST / "confirmation.json")
    if data["profile"] != digest(DEST / "profile.json") or data["selected"][tag] != digest(
        selected
    ):
        raise ValueError("Changed output")
    prior = read(DEST / (tag + ".json"))["rows"] if tag in SETS else None
    scores = []
    for i, ((r, _x, _h), prediction, (t, other)) in enumerate(
        zip(blocks(tag), read(selected), labels(tag), strict=True)
    ):
        if r["uid"] != prediction["uid"] or t["uid"] != r["uid"] or r["key"] != prediction["key"]:
            raise ValueError("Misaligned target")
        truth = from_wkt(t["reference"])
        p = from_wkt(r["p"])
        outcome = {m: measure(p, truth, prediction[m], r["g"], other) for m in METHODS}
        if prior and prior[i]["after"] != outcome["initial"]:
            raise ValueError("Different first run")
        if any(v["neighbour"] for v in outcome.values()):
            raise ValueError("Joined a neighbour")
        scores.append(
            dict(
                index=i,
                uid=r["uid"],
                tile=r["tile"],
                key=r["key"],
                group=r["group"],
                kind=t["kind"],
                candidate=bool(r["count"]),
                withNeighbours=bool(other),
                focus=bool(prior and prior[i]["focus"]),
                deferred=prediction["action"],
                **outcome,
            )
        )
    summary = {k: summarise(scores, k, METHODS, False) for k in ("level", "intact")}
    if tag == "standard":
        subset = [r for r in scores if r["focus"]]
        summary["subset"] = dict(
            rows=len(subset),
            recovered=sum(r["after"]["recovered"] for r in subset),
            safe=sum(r["safe"]["recovered"] for r in subset),
            actions=Counter(r["deferred"] for r in subset),
        )
        print(summary["subset"])
    if tag in ARCHIVES:
        old = read(OUT / (tag + ".json"))["summary"]
        for k in old:
            if k in summary and abs(old[k]["after"]["iou"] - summary[k]["before"]["iou"]) > 1e-9:
                raise ValueError("Archived score changed")
    for k in ("level", "intact"):
        o = summary[k]
        print(
            tag,
            k,
            o["n"],
            [(o[m]["misses"], o[m]["false"], round(float(o[m]["iou"]) * 100, 4)) for m in METHODS],
        )
    changed = [r for r in scores if any(r[m]["changed"] for m in METHODS) or r["focus"]]
    write(DEST / (tag + "-recheck.json"), dict(summary=summary, changed=changed))
    write(DIR / (tag + "-scores.json"), scores)
    return summary


def run():
    verify()
    w = refined()
    hashes = {tag: freeze(tag, w) for tag in GROUPS}
    write(
        DEST / "confirmation.json",
        dict(
            selected=hashes,
            profile=digest(DEST / "profile.json"),
            script=digest(Path(__file__)),
            original=digest(DEST / "freeze.json"),
        ),
    )
    summary = {tag: compare(tag) for tag in GROUPS}
    write(
        DEST / "comparison.json",
        dict(summary=summary, confirmation=digest(DEST / "confirmation.json")),
    )


if __name__ == "__main__":
    run()

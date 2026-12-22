"""Second opinion on positive drawings. Separate reports preserve both experiments."""

import numpy as np

from .blind_lower_sections import DIR
from .check_wide_lower_sections import gather
from .collect_lower_sections import GROUPS, OUT, digest, load, read, write
from .select_patch_support import infer


def responses():
    trial = read(OUT / "context.json")
    if trial["weights"] != digest(OUT / "context.npz") or trial["baseline"] != digest(
        OUT / "model.json"
    ):
        raise ValueError("Changed verifier")
    with np.load(OUT / "context.npz") as ck:
        model = dict(ck)

    def verify(x):
        s = float(infer(x[None], model)[0])
        return dict(score=s, retain=s > trial["cut"])

    old = read(OUT / "stress-predictions.json")["groups"]
    regular = {}
    for group in GROUPS[2:]:
        rows, x = load(group)
        i = 0
        for r in rows:
            q = old[group]["proposals"].get(r["key"], {}).get("mapped") or {}
            if q.get("outline"):
                regular[group + "-" + r["key"]] = verify(x[i + q["index"]])
            i += r["count"]
    wide = []
    frozen = iter(read(OUT / "wide-predictions.json")["rows"])
    for tile, checks, _, _ in gather():
        if digest(DIR / (tile + ".npy")) != checks[0]:
            raise ValueError("Stale candidate data")
        data = read(DIR / (tile + "-inputs.json"))
        x = np.load(DIR / (tile + ".npy"))
        i = 0
        for r in data["items"]:
            rec = next(frozen)
            if rec["tile"] != tile or rec["uid"] != r["uid"]:
                raise ValueError("Changed order")
            q = rec["final"] or {}
            if q.get("outline"):
                wide.append(dict(uid=r["uid"], **verify(x[i + q["index"]])))
            i += len(r["q"])
    write(
        OUT / "context-predictions.json",
        dict(regular=regular, wide=wide, context=digest(OUT / "context.json")),
    )


def score():
    pred = read(OUT / "context-predictions.json")
    wider = iter(pred["wide"])
    report = {}
    for name in ("wide", "stress"):
        source = read(OUT / (name + ".json"))
        rows = source["changed" if name == "wide" else "rows"]
        table = {}
        for kind in ("level", "intact"):
            counts = source["summary"][kind]
            data = counts["mapped"].copy()
            table[kind] = data
        checks = []
        for r in rows:
            value = r["mapped"]
            if not value["changed"]:
                continue
            if name == "wide":
                v = next(wider).copy()
                if v.pop("uid") != r["uid"]:
                    raise ValueError("Wrong row")
            else:
                v = pred["regular"].get(r["group"] + "-" + r["key"])
                if v is None:
                    continue
            checks.append(
                dict(
                    uid=r["uid"],
                    kind=r["kind"],
                    recovered=value["recovered"],
                    false=value["false"],
                    **v,
                )
            )
            if v["retain"]:
                continue
            prev = r["before"]
            kind = r["kind"]
            data = table[kind]
            data["worse"] -= int(prev["iou"] > value["iou"] + 1e-7)
            for k in (
                "excessM2",
                "matchedM2",
                "missingM2",
                "changed",
                "false",
                "neighbour",
                "recovered",
            ):
                data[k] += prev[k] - value[k]
            if kind == "level":
                data["misses"] += value["recovered"] - prev["recovered"]
            data["iou"] += (prev["iou"] - value["iou"]) / source["summary"][kind]["n"]
        report[name] = dict(summary=table, checks=checks)
        print(name, table)
    write(
        OUT / "context-results.json",
        dict(results=report, source=digest(OUT / "context-predictions.json")),
    )


if __name__ == "__main__":
    responses()
    score()

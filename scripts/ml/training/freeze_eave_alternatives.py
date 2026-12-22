"""Freeze all source drawings before opening the independent visual reads."""

import hashlib
from pathlib import Path

import numpy as np
from shapely import Polygon, union_all

from .. import roof_eave_alternatives as alt
from .. import roof_eave_decision as decision
from . import prepare_eave_alternatives as sample
from . import train_eave_alternatives as training
from .prepare_eave_alternatives import (
    OUT,
    base,
    digest,
    parent,
    read,
    reserve,
    save,
    verify_parent,
)

LOCK = OUT / "locked.json"
MODES = ("parent", "review", "rule", "chosen", "strict")
OLDREPORT = "7ce960a74e2591681ed0e5621637279af6613ad3109c8184c9bd143a0165a6c3"


def verify():
    verify_parent()
    if digest(parent.OUT / "report.json") != OLDREPORT:
        raise ValueError("Replay labels changed")
    if read(OUT / "allocation.json")["source"] != digest(Path(sample.__file__)):
        raise ValueError("Reservation changed")


def signature():
    return dict(
        parent=digest(parent.LOCK),
        previous=OLDREPORT,
        source=digest(Path(__file__)),
        training=digest(OUT / "fit.json"),
        weights=digest(training.FILE),
        assessment=digest(Path(__file__).with_name("score_eave_alternatives.py")),
        allocation=digest(OUT / "allocation.json"),
        predictions=digest(OUT / "predictions.json"),
    )


def options(p, rgb, g, near, actions, trained):
    weights, cutoff = trained
    candidates = alt.options(p, rgb, g, near, actions)
    for c, value in zip(candidates, decision.predict(candidates, weights), strict=True):
        c["score"] = round(float(value), 8)
    rule = decision.apply(actions, candidates, None)
    chosen = decision.apply(actions, candidates, cutoff)
    # Compare requiring a learned vote on the optical override as well.
    idx, _ = decision.select(actions["review"]["status"], candidates, cutoff)
    strict = (
        actions["review"]
        if isinstance(idx, int) and candidates[idx]["score"] < cutoff
        else chosen
    )
    for c in candidates:
        x = c.pop("x")
        c["ends"] = round(float(x[24]), 3)
        c["delta"] = round(float(x[26]), 3)
        c["photoGap"] = round(float(x[4]), 3)
    return dict(
        parent=actions["parent"],
        review=actions["review"],
        rule=rule,
        chosen=chosen,
        strict=strict,
    ), candidates


def geometry(p, choice):
    return Polygon(choice["proposal"]) if choice["proposal"] else p


def record(uid, group, code, p, rgb, g, near, actions, trained, **meta):
    modes, candidates = options(p, rgb, g, near, actions, trained)
    if near is None:
        raise ValueError("Neighbour state missing")
    union = union_all(near)
    safety = {}
    for name, out in modes.items():
        q = geometry(p, out)
        extra = q.difference(p).intersection(union).area * g * g
        if not q.is_valid or extra > 0.01:
            raise ValueError(("Unsafe proposal", uid, group, name, extra))
        safety[name] = round(extra, 5)
    return dict(
        uid=uid,
        group=group,
        code=code,
        sha=hashlib.sha256(rgb.tobytes()).hexdigest(),
        g=g,
        p=np.array(p.exterior.coords).tolist(),
        actions=modes,
        options=candidates,
        added=safety,
        existing=round(p.intersection(union).area * g * g, 4),
        **meta,
    )


def current(p, rgb, g, z, near, pack):
    return parent.route(p, rgb, g, near, base.run(p, rgb, g, z, near, pack))


def fresh(trained, pack):
    for a, p, rgb, z, near in sample.sources():
        act = current(p, rgb, reserve.G, z, near, pack)
        yield record(
            a["uid"],
            a["stratum"],
            a["code"],
            p,
            rgb,
            reserve.G,
            near,
            act,
            trained,
            site=a["site"],
            sensor=act["combined"].get("mode", "unchanged"),
        )


def replay(trained):
    oldrows = read(parent.OUT / "predictions.json")
    prev = {(v["group"], v["code"]): v for v in oldrows if v["group"] in ("first", "confirm")}
    for name in ("first", "confirm"):
        for a, p, rgb, _z, near in parent.capture(name == "confirm"):
            v = prev[name, a["code"]]
            if v["sha"] != a["sha"] or not p.equals_exact(Polygon(v["p"]), 1e-6):
                raise ValueError("Replay changed")
            yield record(
                a["uid"],
                name,
                a["code"],
                p,
                rgb,
                v["g"],
                near,
                v["actions"],
                trained,
                site=a["site"],
            )
    past = (v for v in oldrows if "layer" in v)
    for v, (prior, near) in zip(past, parent.archive(), strict=True):
        if any(prior[k] != v[k] for k in ("uid", "tile", "group", "index", "layer", "p", "sha")):
            raise ValueError("Mixed archive submissions")
        photo = base.photo(base.audit.frozen.data.CHIPS / (v["uid"] + ".png"), v["sha"])
        code = f"{v['uid'][3:11]}-{v['index']}-{v['layer']}"
        yield record(
            v["uid"],
            v["group"],
            code,
            Polygon(v["p"]),
            photo,
            v["g"],
            near,
            v["actions"],
            trained,
            site=v["tile"],
            layer=v["layer"],
            index=v["index"],
        )


def freeze():
    verify()
    if LOCK.exists():
        raise ValueError("Sealed trial")
    trained = training.load()
    fresh_rows = list(fresh(trained, base.weights()))
    if len(fresh_rows) != 32:
        raise ValueError("Missing test roofs")
    rows = [*fresh_rows, *replay(trained)]
    if len(rows) != 3022 or len({(v["group"], v["code"]) for v in rows}) != len(rows):
        raise ValueError("Unpaired submissions")
    save(OUT / "predictions.json", rows)
    save(LOCK, signature())
    print("Sealed", len(rows), digest(LOCK))


if __name__ == "__main__":
    freeze()

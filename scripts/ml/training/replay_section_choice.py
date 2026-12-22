"""Calibrate with separate roofs, then freeze all decisions before scoring."""

from itertools import product
from pathlib import Path

import numpy as np
from shapely import from_wkt

from .. import roof_section_choice as select
from . import collect_section_choices as choices
from . import train_section_pixels as pixels
from .predict_shadow_eaves import write
from .replay_lower_sections import local_images
from .section_rank_data import CACHE, OUT, PREV, TESTS, bank, digest, read, tables


def verify():
    bankinfo = read(CACHE / "responses.json")
    appearance = read(OUT / "appearance.json")
    assert bankinfo["code"] == digest(Path(choices.__file__))
    assert bankinfo["model"] == digest(OUT / "rank.json")
    assert bankinfo["previous"] == digest(PREV / "model.json")
    assert bankinfo["local"] == digest(CACHE / "local.json")
    assert appearance["code"] == digest(Path(pixels.__file__))
    assert appearance["sampling"] == digest(Path(pixels.pixels.__file__))
    assert appearance["sha"] == digest(OUT / "appearance.npz")
    assert bank.split_check() == read(OUT / "rank.json")["splits"]
    for g in ("calibration", "wide-calibration", *TESTS, "wide", "local"):
        scores = read(CACHE / (g + "-colour.json"))
        assert scores["model"] == digest(OUT / "appearance.json")
        assert scores["values"] == digest(CACHE / (g + "-colour.npy"))
        assert scores["pixels"] == digest(CACHE / (g + "-pixels.json"))
        assert bankinfo["scores"][g] == digest(CACHE / (g + "-responses.npy"))


def inputs(group, cal=False):
    if cal and group not in ("calibration", "wide-calibration"):
        raise ValueError("No test labels")
    a = select.votes(
        np.load(CACHE / (group + "-responses.npy")), np.load(CACHE / (group + "-colour.npy"))
    )
    i = 0
    for _tile, rows, _, y, others in tables(group, context=True, judge=cal):
        start = 0
        for r in rows:
            n = r["count"]
            yield r, others[r["uid"]], a[i : i + n], y[start : start + n] if cal else None
            start += n
            i += n
    if i != len(a):
        raise ValueError("Missing proposals")


def calibrate():
    options = []
    for cut, rank in product((0.4, 0.45, 0.5, 0.55, 0.6), (0.65, 0.7, 0.75, 0.8)):
        options.append(
            dict(
                minimum=cut,
                rank=rank,
                appearance=0.65,
                strong=0.55,
                margin=0.25,
                retain=0.4,
                unmapped=read(PREV / "model.json")["aerial"],
            )
        )
    records = []
    for g in ("calibration", "wide-calibration"):
        trials = [dict(hits=0, wrong=0, blocked=0) for _ in options]
        for r, others, a, y in inputs(g, cal=True):
            if not len(a):
                continue
            j = int(a[:, 0].argmax())
            clear = select.clearance([r["q"][j]], others, 0.125, 0.25)[0]
            for s, t in zip(options, trials, strict=True):
                if select.agreed(a, s) is None:
                    continue
                if not clear:
                    t["blocked"] += 1
                else:
                    t["hits"] += int(min(y[j]) >= 0.65)
                    t["wrong"] += int(y[j, 0] < 0.65)
        records.append(trials)
    opts = [dict(policy=o, standard=c, wide=w) for o, c, w in zip(options, *records, strict=True)]
    valid = [o for o in opts if not (o["standard"]["wrong"] or o["wide"]["wrong"])]
    if not valid:
        raise ValueError("No safe policy")
    best = max(
        valid,
        key=lambda v: (
            v["standard"]["hits"] + v["wide"]["hits"],
            v["policy"]["rank"],
            v["policy"]["minimum"],
        ),
    )
    print("calibrated", best)
    write(
        OUT / "model.json",
        dict(
            **best,
            options=opts,
            choice=digest(Path(select.__file__)),
            pixels=digest(OUT / "appearance.json"),
            rankModel=digest(OUT / "rank.json"),
            responses=digest(CACHE / "responses.json"),
            code=digest(Path(__file__)),
        ),
    )
    return best["policy"]


def previous(group):
    if group == "wide":
        for r in read(PREV / "wide-predictions.json")["rows"]:
            p = r["final"]
            yield r["uid"], r["tile"], p if p and "outline" in p else None
        return
    orig = read(bank.PREVIOUS / "stress-predictions.json")["groups"][group]["selected"]
    recent = read(PREV / "stress-predictions.json")["groups"][group]["proposals"]
    for r in bank.load(group)[0]:
        k = r["key"]
        p = recent.get(k, {}).get("mapped")
        yield r["uid"], group, p if p and "outline" in p else orig.get(k)


def local(policy):
    old = read(PREV / "predictions.json")
    changes = old["changes"].copy()
    rows = read(CACHE / "local.json")
    a = select.votes(np.load(CACHE / "local-responses.npy"), np.load(CACHE / "local-colour.npy"))
    i = 0
    checks = {}
    for r, (uid, row, p, off, rgb, g, peers) in zip(rows, local_images(), strict=True):
        assert uid == r["uid"] and uid not in changes and p.wkt == r["p"]
        t = select.choose(
            p,
            r["edges"],
            r["q"],
            a[i : i + r["count"]],
            g,
            policy,
            neighbours=peers,
            incomplete=True,
            rgb=rgb,
        )
        i += r["count"]
        checks[uid] = t
        if pick := t.get("accepted"):
            part = (np.asarray(pick["part"]) - off).tolist()
            changes[uid] = dict(
                outline=(np.asarray(pick["outline"]) - off).tolist(),
                review=True,
                photo=row["source"],
                evidence=dict(
                    attached=part,
                    level="unverified",
                    join=[part[0], part[-2]],
                    offset=off.tolist(),
                    score=pick["score"],
                ),
            )
    assert i == len(a)
    write(
        OUT / "predictions.json",
        dict(
            rows=old["rows"],
            changes=changes,
            checks=checks,
            base=digest(PREV / "predictions.json"),
            model=digest(OUT / "model.json"),
        ),
    )
    print("local", len(rows), len(changes) - len(old["changes"]))


def replay():
    verify()
    policy = calibrate()
    local(policy)
    groups = {}
    for g in (*TESTS, "wide"):
        rows = []
        for (r, others, a, _), (uid, tile, prior) in zip(inputs(g), previous(g), strict=True):
            assert uid == r["uid"] and tile == r.get("tile", g)
            pick = select.choose(
                from_wkt(r["p"]),
                r["edges"],
                r["q"],
                a,
                0.125,
                policy,
                neighbours=others,
                previous=prior,
            )
            rows.append(dict(key=r["key"], uid=uid, **pick))
        groups[g] = rows
        print(g, len(rows), sum(bool(k["accepted"]) for k in rows))
    write(
        OUT / "frozen.json",
        dict(
            groups=groups,
            local=digest(OUT / "predictions.json"),
            model=digest(OUT / "model.json"),
            prior={
                name: digest(PREV / name)
                for name in ("stress-predictions.json", "wide-predictions.json")
            },
        ),
    )


if __name__ == "__main__":
    replay()

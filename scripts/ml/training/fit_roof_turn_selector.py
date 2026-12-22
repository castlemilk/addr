"""Train a turn selector on genuine steps and misregistered straight eaves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_level_support import segments
from ..roof_step_chain import frame, pixels, profiles
from ..roof_turns import proposed, turn_fields
from .train_roof_turns import OUT, WORK, device, digest, profile_net, read, sources, weights, write
from .train_step_chain import roster, survey


def trials(row):
    cv2.setNumThreads(1)
    info = survey(row)
    if not info or row["reference"]["policy"] not in ("intact", "separate"):
        return []
    p, _, rgb, g, seed = info
    a = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        a = a[::-1]
    rng = np.random.default_rng(seed + 95683)
    cases = []
    straight = 0
    for i in rng.permutation(len(a)):
        z = np.roll(a, -i, axis=0)
        q, basis = frame(z, g)
        for count in (3, 1):
            end = count * 2 - 1
            if len(q) < end + 3 or not 4 <= q[end, 0] <= 29:
                continue
            d = np.diff(q[: end + 1], axis=0)
            if (d[::2, 0] < 0.8).any() or (abs(d[::2, 1]) > 0.28).any():
                continue
            if count == 3:
                if (abs(d[1::2, 0]) > 0.35).any() or d[1, 1] * d[3, 1] < 0.15:
                    continue
                if max(abs(q[: end + 1, 1])) > 15:
                    continue
                anchor = np.average(q[:end:2, 1], weights=d[::2, 0])
                # Perturb the outline only. Native imagery never changes.
                tweaks = [
                    (0.0, 0.0),
                    (rng.uniform(-0.35, 0.35), rng.uniform(-0.025, 0.025)),
                    (rng.uniform(-0.50, 0.5), rng.uniform(-0.045, 0.045)),
                ]
            else:
                if straight >= 2:
                    continue
                straight += 1
                anchor = 0.0
                tweaks = [
                    (rng.uniform(-0.65, 0.65), rng.choice([-1.0, 1.0]) * rng.uniform(0.03, 0.155))
                ]
            width = q[end, 0]
            for delta, slope in tweaks:
                x = np.array([0, width])
                path = np.column_stack([x, anchor + delta + slope * (x - width / 2)])
                damaged = np.vstack([path @ basis / g + z[0], z[end + 1 :]])
                crop = Polygon(damaged)
                if not crop.is_valid or crop.area < p.area * 0.60:
                    continue
                cases.append(
                    (
                        row["input"]["id"],
                        count,
                        p.wkt,
                        damaged,
                        g,
                        row["input"]["image"],
                        pixels(rgb, g, damaged),
                    )
                )
    return cases


def prepare():
    import torch

    sources()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    dev = device()
    a = profile_net().to(dev)
    b = weights().to(dev)
    for group in ["train", "calibration"]:
        observations = []
        seen = set()
        total = {1: 0, 3: 0}
        with ProcessPoolExecutor(4) as pool:
            tasks = pool.map(trials, (s for _, s in roster(group)), chunksize=12)
            stream = (r for chunk in tasks for r in chunk)
            while batch := list(islice(stream, 48)):
                chip = [item[-1] for item in batch]
                fields = turn_fields(b, chip, np.maximum(-16, np.log(profiles(a, chip) + 1.0e-8)))
                for item, field in zip(batch, fields, strict=True):
                    uid, count, truth, r, g, img, _ = item
                    total[count] += 1
                    seen.add(uid)
                    if field[1].max() < 0.45:
                        continue
                    rgb = cv2.imread(img["path"])[:, :, ::-1].copy()
                    q, basis = frame(r, g)
                    ls = (segments(rgb, g) - r[0]) @ basis.T * g
                    answer, _ = proposed(field, q, ls, basis, r[0], g, rgb, Polygon(r), -0.75)
                    if not answer:
                        continue
                    poly, ev = answer
                    observations.append(
                        dict(
                            id=uid,
                            runs=count,
                            truth=truth,
                            crop=r.tolist(),
                            image=img,
                            g=g,
                            candidate=list(poly.exterior.coords),
                            evidence=ev,
                        )
                    )
                if sum(total.values()) % 2400 == 0:
                    print(group, len(seen), total, len(observations))
        print(group, len(seen), total, len(observations))
        write(
            WORK / (group + "-choices.json"),
            dict(
                model=digest(OUT / "model.json"), ids=sorted(seen), total=total, rows=observations
            ),
        )


def samples(group):
    from shapely import from_wkt

    from ..roof_turns import adjust, evidence
    from .check_step_chain import measure

    pack = read(WORK / (group + "-choices.json"))
    if pack["model"] != digest(OUT / "model.json"):
        raise ValueError("Old features")
    allowed = {row["input"]["id"]: row["input"]["image"]["sha256"] for _, row in roster(group)}
    ids = set(pack["ids"])
    if len(ids) != len(pack["ids"]) or not ids.issubset(allowed):
        raise ValueError("Wrong training partition")
    rows = []
    for item in pack["rows"]:
        if item["id"] not in ids or item["image"]["sha256"] != allowed[item["id"]]:
            raise ValueError("Photo outside the declared split")
        r = np.array(item["crop"])
        p = Polygon(r)
        if digest(Path(item["image"]["path"])) != item["image"]["sha256"]:
            raise ValueError("Survey image changed")
        rgb = cv2.imread(item["image"]["path"])[:, :, ::-1].copy()
        g = item["g"]
        q, basis = frame(r, g)
        ls = (segments(rgb, g) - r[0]) @ basis.T * g
        new, ev = adjust(
            q, ls, basis, r[0], g, rgb, p, Polygon(item["candidate"]), item["evidence"]
        )
        z = evidence(q, ls, basis, r[0], g, rgb, ev)
        ref = from_wkt(item["truth"])
        stats = measure(ref, p, new, g)
        ok = (
            item["runs"] > 1
            and stats["hit"]
            and not stats["false"]
            and new.symmetric_difference(ref).area < p.symmetric_difference(ref).area
        )
        rows.append(dict(id=item["id"], true=ok, straight=item["runs"] == 1, features=z))
    return pack, rows


def fit():
    from sklearn.linear_model import LogisticRegression

    from ..roof_turns import probability

    sources()
    cfg, train = samples("train")
    check, val = samples("calibration")
    if set(cfg["ids"]) & set(check["ids"]):
        raise ValueError("Shared roofs")
    keys = list(train[0]["features"])
    x = np.array([[r["features"][k] for k in keys] for r in train])
    y = np.array([r["true"] for r in train])
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1.0e-6)
    head = LogisticRegression(C=0.2, max_iter=250, random_state=101).fit(
        np.clip((x - mean) / std, -3, 3), y
    )
    result = dict(
        keys=keys,
        mean=mean.tolist(),
        scale=std.tolist(),
        coef=head.coef_[0].tolist(),
        bias=float(head.intercept_[0]),
        model=cfg["model"],
    )
    scores = np.array([probability(r["features"], result) for r in val])
    straight = np.array([r["straight"] for r in val])
    positive = np.array([r["true"] for r in val])
    # Prefer retaining the original where calibration would alter an intact side.
    result["straightCutoff"] = max(0.5, float(scores[straight].max(initial=0)))
    cutoff = max(0.5, float(scores[~positive].max(initial=0)))
    use = scores > cutoff
    result.update(
        cutoff=cutoff,
        train=dict(
            roofs=len(cfg["ids"]), sides=cfg["total"], proposals=len(train), useful=int(y.sum())
        ),
        calibration=dict(
            roofs=len(check["ids"]),
            sides=check["total"],
            proposals=len(val),
            useful=int(positive.sum()),
            selected=int(use.sum()),
            correct=int((positive & use).sum()),
            straight=int((straight & use).sum()),
        ),
    )
    print(result["train"], result["calibration"], result["cutoff"])
    write(OUT / "selector.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "fit"])
    (prepare if parser.parse_args().action == "prepare" else fit)()

"""Learn which candidate preserves the rest of a roof from disjoint survey tiles."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_step_chain import frame, pixels
from ..roof_turn_selection import eligible, fields, offers
from .train_roof_turns import (
    OUT as PREV,
)
from .train_roof_turns import (
    WORK as CACHE,
)
from .train_roof_turns import (
    device,
    digest,
    profile_net,
    read,
    sources,
    split_check,
    weights,
    write,
)
from .train_step_chain import roster, survey

OUT = PREV / "selection"
WORK = CACHE / "selection"


def examples(row):
    cv2.setNumThreads(1)
    item = survey(row)
    if not item or row["reference"]["policy"] not in ("intact", "separate"):
        return []
    p, _, rgb, g, seed = item
    source = row["input"]
    ring = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        ring = ring[::-1]
    rng = np.random.default_rng(seed + 642568)
    out = []
    counts = Counter()
    for i in rng.permutation(len(ring)):
        a = np.roll(ring, -i, axis=0)
        q, basis = frame(a, g)
        for runs in [3, 1, 2]:
            end = 2 * runs - 1
            if len(q) < end + 3 or not 3.6 <= q[end, 0] <= 29:
                continue
            if runs != 3 and counts[runs] >= 2:
                continue
            d = np.diff(q[: end + 1], axis=0)
            if (
                (d[::2, 0] < 0.65).any()
                or (abs(d[::2, 1]) > 0.31).any()
                or (abs(d[1::2, 0]) > 0.4).any()
            ):
                continue
            if runs > 1 and min(abs(d[1::2, 1])) < 0.23:
                continue
            if runs == 3 and d[1, 1] * d[3, 1] < 0.10:
                continue
            if np.ptp(q[: end + 1, 1]) > 14.0:
                continue
            centre = np.average(q[:end:2, 1], weights=d[::2, 0])
            counts[runs] += 1
            if runs == 1:
                # Intact and tilted negatives, including rows with nearby structures.
                shifts = (
                    [("intact", 0.0, 0.0)]
                    if counts[runs] == 1
                    else [("tilted", rng.uniform(-0.55, 0.55), rng.uniform(-0.11, 0.11))]
                )
            elif runs == 2:
                # A real single turn can resemble the larger step of a pair.
                if counts[runs] > 1:
                    continue
                shifts = [("single", rng.uniform(-0.18, 0.18), rng.uniform(-0.015, 0.015))]
            else:
                shifts = [("steps", 0.0, 0.0)] + [
                    ("steps", rng.uniform(-offset, offset), rng.uniform(-tilt, tilt))
                    for offset, tilt in [(0.12, 0.01), (0.35, 0.025), (0.55, 0.05), (0.75, 0.025)]
                ]
            width = q[end, 0]
            for kind, shift, tilt in shifts:
                x = np.array([0, width])
                flat = np.column_stack([x, centre + shift + tilt * (x - width / 2)])
                arr = np.vstack([flat @ basis / g + a[0], a[end + 1 :]])
                if not eligible(frame(arr, g)[0]):
                    continue
                damaged = Polygon(arr)
                if not damaged.is_valid or damaged.area < p.area * 0.60:
                    continue
                out.append(
                    (
                        dict(
                            id=source["id"],
                            image=source["image"],
                            category=kind,
                            truth=p.wkt,
                            g=g,
                            ring=arr.tolist(),
                        ),
                        pixels(rgb, g, arr),
                    )
                )
    return out


def prepare():
    cv2.setNumThreads(1)
    sources()
    dev = device()
    a = profile_net().to(dev)
    net = weights().to(dev)
    splits = split_check()
    WORK.mkdir(parents=True, exist_ok=True)
    for key in ("train", "calibration"):
        seen = set()
        counts = Counter()
        stored = []
        path = WORK / (key + ".f16")
        with path.open("wb") as cache, ProcessPoolExecutor(4) as pool:
            batches = pool.map(examples, (r for _, r in roster(key)), chunksize=16)
            stream = (v for group in batches for v in group)
            while group := list(islice(stream, 48)):
                rows, chips = zip(*group, strict=True)
                for r, h in zip(rows, fields(a, net, chips), strict=True):
                    seen.add(r["id"])
                    counts[r["category"]] += 1
                    if offers(h):
                        stored.append(r)
                        h.astype("f2").tofile(cache)
                if counts.total() % 2400 == 0:
                    print(key, len(seen), counts, len(stored))
        print(key, len(seen), counts, len(stored))
        write(
            WORK / (key + ".json"),
            dict(
                ids=sorted(seen),
                counts=dict(counts),
                rows=stored,
                split=splits[key],
                model=digest(PREV / "model.json"),
                fields=digest(path),
            ),
        )


def examples_with_scores(group):
    from shapely import from_wkt

    from ..roof_turn_selection import describe, segments
    from .check_roof_turns import whole_roof
    from .check_step_chain import measure

    out = []
    for row, h in group:
        img = row["image"]
        rgb = cv2.imread(img["path"])[:, :, ::-1].copy()
        a = np.asarray(row["ring"])
        p = Polygon(a)
        g = row["g"]
        result = describe(h.astype("f4"), p, rgb, g, a, segments(rgb, g))
        if result:
            poly, ev, f = result
            ref = from_wkt(row["truth"])
            old = measure(ref, p, p, g)
            new = measure(ref, p, poly, g)
            # Penalise cuts of sound corners even if another area is added.
            lost = ref.intersection(p).difference(poly).area * g * g
            gain = ref.difference(p).intersection(poly).area * g * g
            good = (
                whole_roof(old, new)["improved"]
                and lost < 0.60 * gain
                and new["extra"] <= old["extra"] + 0.25 * gain
            )
            out.append(
                dict(
                    id=row["id"],
                    crop=row,
                    outline=list(poly.exterior.coords),
                    evidence=ev,
                    category=row["category"],
                    features=f,
                    good=good,
                    recovered=new["hit"],
                    false=new["false"],
                    lost=lost,
                    gained=gain,
                    worse=new["iou"] < old["iou"] - 1e-6,
                    delta=100 * (new["iou"] - old["iou"]),
                )
            )
    return out


def feature_job(job):
    cv2.setNumThreads(1)
    key, start, rows = job
    data = np.memmap(
        WORK / (key + ".f16"),
        mode="r",
        dtype="f2",
        shape=(len(rows), 3, 112, 80),
        offset=start * 3 * 112 * 80 * 2,
    )
    return examples_with_scores(zip(rows, data, strict=True))


def features():
    splits = split_check()
    seen = set()
    for key in ["train", "calibration"]:
        pack = read(WORK / (key + ".json"))
        if (
            pack["split"] != splits[key]
            or pack["model"] != digest(PREV / "model.json")
            or pack["fields"] != digest(WORK / (key + ".f16"))
        ):
            raise ValueError("Stale fields")
        photos = {row["input"]["id"]: row["input"]["image"]["sha256"] for _, row in roster(key)}
        if seen.intersection(pack["ids"]) or not set(pack["ids"]) <= photos.keys():
            raise ValueError("Invalid roofs")
        seen.update(pack["ids"])
        rows = pack["rows"]
        checked = set()
        for r in rows:
            item = r["image"]
            if photos[r["id"]] != item["sha256"]:
                raise ValueError("Unexpected photo")
            if item["path"] not in checked:
                if digest(Path(item["path"])) != item["sha256"]:
                    raise ValueError("Old photo")
                checked.add(item["path"])
        items = []
        with ProcessPoolExecutor(5) as pool:
            for i, group in enumerate(
                pool.map(feature_job, ((key, i, rows[i : i + 64]) for i in range(0, len(rows), 64)))
            ):
                items.extend(group)
                if i % 32 == 0:
                    print(key, i * 64, len(items))
        print(key, len(items), Counter((r["category"], r["good"]) for r in items))
        write(
            WORK / (key + "-features.json"),
            dict(
                split=splits[key],
                model=pack["model"],
                ids=pack["ids"],
                counts=pack["counts"],
                rows=items,
            ),
        )


def train_head(rows, cal, *, specialist):
    from sklearn.linear_model import LogisticRegression

    from ..roof_turn_selection import PAIR_KEYS, paired, predict, route

    if specialist:
        rows = [r for r in rows if paired(r["features"])]
    keys = list(PAIR_KEYS) if specialist else list(rows[0]["features"])
    clip = 3.0 if specialist else 4.0
    x = np.array([[r["features"][k] for k in keys] for r in rows])

    def target(r):
        # Single returns are also useful training corrections if they
        # demonstrably improve coverage and preserve the rest of the roof.
        return r["good"] and (
            r["category"] == "steps" or (not specialist and r["category"] == "single")
        )

    y = np.array([target(r) for r in rows])
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1.0e-8)
    clf = LogisticRegression(C=0.20, max_iter=300).fit(np.clip((x - mu) / sd, -clip, clip), y)
    head = dict(
        keys=keys,
        mean=mu.tolist(),
        scale=sd.tolist(),
        clip=clip,
        weights=clf.coef_[0].tolist(),
        bias=float(clf.intercept_[0]),
        training=len(y),
        positive=int(y.sum()),
    )
    bad = [(predict(r["features"], head), route(r["features"])) for r in cal if not target(r)]
    # Never infer a cutoff from test set outcomes. .5 is the floor, including
    # when no calibration negatives have independent native confirmation.
    head["threshold"] = max([0.5] + [s for s, k in bad if not specialist or k == "paired returns"])
    head["measured"] = max([0.5] + [s for s, k in bad if k == "three measured runs"])
    return head


def margin_cost(rows):
    """Choose a global trim allowance on training photos only.

    Minimise false additions and regressions first, then lost corners
    beyond two native pixels. Break ties by area, charging double for
    missing roof.
    """
    from shapely import from_wkt
    from shapely.geometry import Point

    from ..roof_level_support import segments
    from ..roof_turn_endpoints import refine
    from .check_step_chain import measure

    samples = [
        dict(pixels=n / 2, cost=0.0, corners=0, hits=0, false=0, missing=0.0, extra=0.0, worse=0)
        for n in range(5)
    ]
    for item in rows:
        r = item["crop"]
        g = r["g"]
        rgb = cv2.imread(r["image"]["path"])[:, :, ::-1].copy()
        lines = segments(rgb, g)
        a = np.asarray(r["ring"])
        p = Polygon(a)
        target = from_wkt(r["truth"])
        points = [Point(pt) for pt in target.exterior.coords[:-1] if p.distance(Point(pt)) <= 2.0]
        ref = measure(target, p, p, g)
        for result in samples:
            alt, _ = refine(
                a, rgb, g, lines, Polygon(item["outline"]), item["evidence"], result["pixels"]
            )
            m = measure(target, p, alt, g)
            lost = sum(alt.distance(pt) > 2.0 for pt in points)
            result["corners"] += lost
            result["hits"] += m["hit"]
            result["false"] += m["false"]
            result["worse"] += m["iou"] < ref["iou"] - 1e-6
            result["cost"] += m["missing"] * 2 + m["extra"]
            result["missing"] += m["missing"]
            result["extra"] += m["extra"]
    return samples


def fit():
    from ..roof_turn_selection import assess

    splits = split_check()
    partitions = []
    for key in ("train", "calibration"):
        data = read(WORK / (key + "-features.json"))
        if data["split"] != splits[key] or data["model"] != digest(PREV / "model.json"):
            raise ValueError("Stale candidate features")
        allowed = {r["input"]["id"] for _, r in roster(key)}
        ids = set(data["ids"])
        if not ids <= allowed or any(r["id"] not in ids for r in data["rows"]):
            raise ValueError("Wrong split")
        partitions.append(data)
    learn, cal = partitions
    if set(learn["ids"]).intersection(cal["ids"]):
        raise ValueError("Shared roofs")
    model = dict(
        parent=digest(PREV / "model.json"),
        weights=digest(PREV / "returns.npz"),
        selector=digest(PREV / "selector.json"),
        splits=splits,
    )
    for name in ("whole", "paired"):
        model[name] = train_head(learn["rows"], cal["rows"], specialist=name == "paired")
        print(name, model[name]["training"], model[name]["positive"], model[name]["threshold"])
    for key, data in zip(("train", "calibration"), partitions, strict=True):
        accepted = []
        for item in data["rows"]:
            if assess(item["features"], model):
                accepted.append(item)
        model[key] = dict(
            roofs=len(data["ids"]),
            counts=data["counts"],
            fits=len(data["rows"]),
            marginTest=margin_cost(accepted),
            accepted=len(accepted),
            false=sum(r["false"] for r in accepted),
            worse=sum(r["worse"] for r in accepted),
            good=sum(r["good"] for r in accepted),
            digest=digest(WORK / (key + "-features.json")),
        )
        print(key, model[key])
    choices = model["train"]["marginTest"]
    model["pixels"] = min(choices, key=lambda t: (t["false"], t["worse"], t["corners"], t["cost"]))[
        "pixels"
    ]
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / "model.json", model)


if __name__ == "__main__":
    actions = dict(prepare=prepare, features=features, fit=fit)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()

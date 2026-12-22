"""Train a whole-roof aerial verifier on a source-disjoint bank of surveyed wings."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..direct_valleys import SIDE, roof_chip
from .small_eave_returns import digest, read, write
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import WORK

ARCHIVE = Path(".run/roof-faces-v32/tiles/train")
DEV_TILE = "2600-1198"
GRID = SIDE // 2


def heat(mask, width):
    if not mask.any():
        return mask
    dist = cv2.distanceTransform(np.uint8(mask < 45), cv2.DIST_L2, 5)
    return np.uint8(np.rint(255 * np.exp(-0.5 * (dist / width) ** 2)))


def chip_record(row):
    from PIL import Image
    from shapely.geometry import Polygon

    cv2.setNumThreads(1)
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    g = row["metresPerPixel"]
    rgb = []
    for photo in (row["image"], row.get("registeredPhoto")):
        if not photo:
            continue
        path = Path(photo["path"])
        if digest(path) != photo["sha256"]:
            raise ValueError("Changed training aerial")
        with Image.open(path) as im:
            x, origin, step = roof_chip(im, roof, g)
        rgb.append(x)
    y = np.zeros((10, GRID, GRID), np.uint8)
    kinds = ["valley", "ridge", "hip", "terrace-step"]
    for q in row["internalLines"]:
        if q["kind"] not in kinds:
            continue
        pts = np.rint((((np.array(q["points"]) - origin) / step - 0.5) / 2) * 16).astype("i4")
        idx = kinds.index(q["kind"])
        cv2.polylines(y[idx], [pts], False, 255, 1, cv2.LINE_AA, 4)
        if not idx:
            for pt in pts[[0, -1]]:
                cv2.circle(y[4], tuple(pt), 10, 255, -1, cv2.LINE_AA, 4)
    for i in range(5):
        y[i] = heat(y[i], 0.95 if i == 4 else 0.76)
    valid = cv2.resize(rgb[0][:, :, 3], (GRID, GRID), interpolation=cv2.INTER_AREA)
    y[7:9] = valid
    tri = np.array(row["survey"]["triangles"])
    pix = (tri[:, :, :2] * [1, -1]) / g + np.array(row["survey"]["pixelOrigin"])
    xy = (((pix - origin) / step - 0.5) / 2 * 16).round().astype("i4")
    y[5:7] = 128
    for k in np.argsort(tri[:, :, 2].mean(1)):
        t = tri[k]
        basis = t[1:, :2] - t[0, :2]
        if abs(np.linalg.det(basis)) <= 0.06:
            continue
        grade = np.linalg.solve(basis, t[1:, 2] - t[0, 2]) * [1, -1]
        for c, gr in enumerate(grade):
            cv2.fillPoly(y[5 + c], [xy[k]], int(np.clip(128 + 80 * gr, 0, 255)), shift=4)
        cv2.fillPoly(y[9], [xy[k]], 255, shift=4)
    return rgb, y, row["id"]


def dataset():
    from .train_valley_junctions import PRIMARY, training_tiles

    groups = splits()
    excluded = {r["id"] for k in ("test", "human-evaluation", "calibration") for r in groups[k]}
    reserved = {r["spatialGroup"] for rows in groups.values() for r in rows}
    banned_sources = {
        p["sha256"]
        for k in ("test", "human-evaluation", "calibration")
        for r in groups[k]
        for p in (r["image"], r.get("registeredPhoto"))
        if p
    }
    canonical = training_tiles()
    roots = set()
    xs, ys, dev, available, inventory = [], [], [], [], {}
    partitions = read(PRIMARY / "survey-partitions.json")
    for path in sorted(ARCHIVE.glob("*-bern.npz")):
        tile = path.stem.removesuffix("-bern")
        if tile in reserved or tile not in canonical:
            raise ValueError("Independent tile was not designated for training")
        with np.load(path, allow_pickle=False) as a:
            import json

            source = json.loads(str(a["source"]))
            if (
                source["image"] != canonical[tile]["sha256"]
                or source["geometry"] != partitions["partitions"][tile]
            ):
                raise ValueError("Archived training provenance differs")
            ids = a["ids"].tolist()
            x = a["chips"]
            gold = a["targets"]
        if (
            roots.intersection(ids)
            or excluded.intersection(ids)
            or source["image"] in banned_sources
        ):
            raise ValueError("A reserved roof or photograph overlaps the extra training bank")
        roots.update(ids)
        y = np.zeros((len(x), 10, GRID, GRID), np.uint8)
        y[:, [0, 1, 2]] = np.rint(255 * gold[:, [5, 3, 4]].astype("f4")).astype("u1")
        y[:, 5:7] = np.clip(128 + 80 * gold[:, :2].astype("f4"), 0, 255).astype("u1")
        y[:, 7] = np.rint(255 * gold[:, 8]).astype("u1")
        y[:, 9] = np.rint(255 * gold[:, 7]).astype("u1")
        for j in range(len(x)):
            # Ends and turns of a surveyed valley, including its junction with a surveyed crest.
            corner = cv2.goodFeaturesToTrack(y[j, 0], 40, 0.09, 2)
            if corner is not None:
                for p in np.rint(corner[:, 0]).astype(int):
                    cv2.circle(y[j, 4], tuple(p), 1, 255, -1)
            joint = np.minimum(y[j, 0], np.maximum(y[j, 1], y[j, 2]))
            y[j, 4] = np.maximum(heat(y[j, 4], 0.9), joint)
        xs.extend(x)
        ys.extend(y)
        dev.extend([tile == DEV_TILE] * len(x))
        available.extend(ids)
        inventory[tile] = dict(
            archive=digest(path),
            roofs=len(x),
            valleyRoofs=int((y[:, 0].max((1, 2)) > 100).sum()),
            role="validation" if tile == DEV_TILE else "training",
        )
    with ProcessPoolExecutor(6) as pool:
        for pictures, y, key in pool.map(chip_record, groups["train"], chunksize=4):
            if key in roots or key in excluded:
                raise ValueError("Duplicate photographic training roof")
            roots.add(key)
            xs.extend(pictures)
            ys.extend([y] * len(pictures))
            dev.extend([False] * len(pictures))
            available.extend([key] * len(pictures))
    x, y, dev = np.stack(xs), np.stack(ys), np.array(dev)
    if not dev.any() or not (~dev).any():
        raise ValueError("Empty spatial training or validation role")
    uid = np.asarray(available)
    positive = y[:, 0].max((1, 2)) > 130
    np.savez(WORK / "field-training.npz", x=x, y=y, dev=dev, positive=positive)
    write(
        WORK / "field-sources.json",
        dict(
            archives=inventory,
            fitRoofs=len(set(uid[~dev])),
            fitCaptures=int((~dev).sum()),
            valleyRoofs=len(set(uid[~dev & positive])),
            validationRoofs=len(set(uid[dev])),
            validationTile=DEV_TILE,
            trainingIds=hashlib.sha256("\n".join(sorted(set(uid[~dev]))).encode()).hexdigest(),
        ),
    )


def train(steps, batch):
    import torch
    from torch.nn import functional as F

    from .train_roof_line_field import LineField

    torch.manual_seed(13817)
    torch.set_num_threads(3)
    rng = np.random.default_rng(13817)
    with np.load(WORK / "field-training.npz", allow_pickle=False) as a:
        x = torch.from_numpy(a["x"]).permute(0, 3, 1, 2)
        y = torch.from_numpy(a["y"])
        positive, dev = a["positive"], a["dev"]
    yes, no = np.flatnonzero(positive & ~dev), np.flatnonzero(~positive & ~dev)
    valid = np.r_[np.flatnonzero(positive & dev)[:90], np.flatnonzero(~positive & dev)[::7][:90]]
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    net = LineField().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    posweights = torch.tensor([14, 6, 7, 8, 10], device=device)[None, :, None, None]

    def load(ix, augment):
        p = x[ix].to(device, dtype=torch.float32) / 255
        t = y[ix].to(device, dtype=torch.float32) / 255
        if augment:
            k = int(rng.integers(4))
            p, t = torch.rot90(p, k, (-2, -1)), torch.rot90(t, k, (-2, -1))
            gx, gy = t[:, 5].clone(), t[:, 6].clone()
            if k:
                t[:, 5], t[:, 6] = [(gy, 1 - gx), (1 - gx, 1 - gy), (1 - gy, gx)][k - 1]
            if rng.random() < 0.5:
                p, t = p.flip((-1,)), t.flip((-1,))
                t[:, 5] = 1 - t[:, 5]
            p[:, :3] = (
                p[:, :3] * float(rng.uniform(0.72, 1.3)) + float(rng.uniform(-0.09, 0.09))
            ).clamp(0, 1)
        return p, t

    def loss(xb, t):
        pred = F.avg_pool2d(net(xb), 2)
        target = t[:, :5]
        known = t[:, 7:8]
        mask = torch.cat((known.expand(-1, 3, -1, -1), t[:, 8:9], known), 1)
        prob = pred[:, :5].sigmoid()
        bce = F.binary_cross_entropy_with_logits(pred[:, :5], target, reduction="none")
        loss = (bce * (1 + posweights * target) * mask).sum((0, 2, 3)) / (mask.sum((0, 2, 3)) + 1)
        dice = 1 - (2 * (prob * target * mask).sum((0, 2, 3)) + 1) / (
            ((prob.square() + target.square()) * mask).sum((0, 2, 3)) + 1
        )
        slope = F.smooth_l1_loss(pred[:, 5:7].tanh(), 2 * t[:, 5:7] - 1, reduction="none")
        return (
            (loss + 0.55 * dice) * pred.new_tensor([2.2, 0.65, 0.65, 0.9, 1.1])
        ).mean() + 0.75 * (slope * t[:, 9:10]).sum() / (2 * t[:, 9:10].sum() + 1)

    best = float("inf")
    stats = []
    print("Training whole-roof field", device, len(yes), len(no), len(valid), flush=True)
    for i in range(1, steps + 1):
        ix = np.r_[rng.choice(yes, batch // 2), rng.choice(no, batch - batch // 2)]
        xb, t = load(ix, True)
        opt.zero_grad(set_to_none=True)
        value = loss(xb, t)
        value.backward()
        opt.step()
        scheduler.step()
        if i % 100 == 0 or i == steps:
            net.eval()
            with torch.no_grad():
                score = float(
                    np.mean(
                        [float(loss(*load(ids, False)).cpu()) for ids in np.array_split(valid, 8)]
                    )
                )
            print(i, round(score, 4), flush=True)
            stats.append([i, round(score, 6)])
            if score < best:
                best = score
                torch.save(
                    {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    WORK / "wing-field.pt",
                )
            net.train()
    net = LineField().eval()
    net.load_state_dict(torch.load(WORK / "wing-field.pt", map_location="cpu", weights_only=True))
    dummy = x[valid[:1]].float() / 255
    dest = WORK / "wing-field.onnx"
    torch.onnx.export(
        net,
        dummy,
        dest,
        input_names=["roof"],
        output_names=["field"],
        opset_version=17,
        dynamo=False,
    )
    from ..roof_line_field import _session

    ort = _session(dest, digest(dest))
    np.testing.assert_allclose(
        net(dummy).detach().numpy(), ort.run(None, {"roof": dummy.numpy()})[0], atol=4e-4, rtol=4e-4
    )
    write(
        WORK / "field-training.json",
        dict(
            weights=digest(dest),
            source=digest(WORK / "field-sources.json"),
            steps=steps,
            batch=batch,
            validation=stats,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["data", "train"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    if args.stage == "data":
        dataset()
    else:
        train(args.steps, args.batch)

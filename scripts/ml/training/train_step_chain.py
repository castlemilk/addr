"""Train a side profile on real surveyed steps and intact straight runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ..roof_canopy import greenery
from ..roof_level_support import sample
from ..roof_step_chain import DY, WIDTH, N, frame, make_net, pixels
from .train_wing_edges import OUT as PREVIOUS
from .train_wing_edges import WORK as CACHE
from .train_wing_edges import digest, read, roster, split_check, survey, write

OUT = PREVIOUS / "steps"
WORK = CACHE / "steps"


def examples(row):
    cv2.setNumThreads(1)
    data = survey(row)
    if data is None or row["reference"]["policy"] not in ("intact", "separate"):
        return
    p, _, rgb, g, seed = data
    rng = np.random.default_rng(seed + 28507)
    pts = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    output = []
    for i in rng.permutation(len(pts)):
        a = np.roll(pts, -i, axis=0)
        q, basis = frame(a, g)
        if q[1, 0] < 0.75:
            continue
        for n in [1, 2, 3, 4]:
            end = n * 2 - 1
            if len(q) < end + 3:
                break
            d = np.diff(q[: end + 1], axis=0)
            down = d[1::2, 1]
            if (
                (d[::2, 0] < 0.75).any()
                or (abs(d[::2, 1]) > 0.35).any()
                or (abs(d[1::2, 0]) > 0.4).any()
                or (abs(down) < 0.30).any()
            ):
                break
            width = q[end, 0]
            if width < 3.6 or width > 29:
                continue
            if n == 1 and (rng.random() > 0.26 or any(r[2] == 1 for r in output)):
                continue
            # Independent registration drift and tilt. Both tree-covered
            # and clear steps come from the original survey, never painted RGB.
            spans = q[: end + 1 : 2, 1]
            start = float((spans.min() + spans.max()) * 0.5)
            if np.ptp(spans) > 15.0:
                continue
            if rng.random() < 0.5:
                start = np.average(spans, weights=d[::2, 0])
            x = (np.arange(WIDTH) + 0.5) * width / WIDTH
            j = np.searchsorted(q[1:end:2, 0], x) * 2
            y = q[j, 1] + (x - q[j, 0]) * d[j, 1] / d[j, 0]
            pts2 = a[0] + np.column_stack([x, y]) @ basis / g
            if (pts2 < 0).any() or (pts2 >= np.array(rgb.shape[:2][::-1])).any():
                continue
            foliage = float(
                greenery(
                    sample(rgb, pts2[:, None] + np.linspace(-0.85, 0.85, 9)[:, None] * basis[1] / g)
                ).mean()
            )
            for _ in range(1 if n == 1 else (2 if n == 2 else 4)):
                shift = rng.uniform(-0.55, 0.55) if n > 1 else rng.uniform(-0.13, 0.13)
                tilt = rng.uniform(-0.055, 0.055) if n > 1 else 0.0
                side = np.array([[0, start + shift], [width, start + shift + width * tilt]])
                yc = (y - start - shift - tilt * x) / (1 + tilt**2) ** 0.5
                if abs(yc).max() > DY * (N / 2 - 4):
                    continue
                damaged = np.vstack([side @ basis / g + a[0], a[end + 1 :]])
                patch = pixels(rgb, g, damaged)
                output.append((patch, yc.astype("f4"), n, foliage))
    if output:
        return row["input"]["id"], output


def prepare():
    split = split_check()
    WORK.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for name in ("train", "calibration"):
            pack = [
                r for r in pool.map(examples, (row for _, row in roster(name)), chunksize=16) if r
            ]
            ids = [r[0] for r in pack]
            x, y, runs, green = zip(*(ex for _, rows in pack for ex in rows), strict=True)
            path = WORK / (name + ".npz")
            np.savez(path, x=np.stack(x), y=np.stack(y), runs=runs, green=green)
            info = dict(
                ids=ids,
                roofs=len(ids),
                sha=digest(path),
                split=split[name],
                windows=len(x),
                counts=np.bincount(runs, minlength=5).tolist(),
                green=int((np.array(green) > 0.10).sum()),
            )
            write(WORK / (name + ".json"), info)
            print(name, {k: v for k, v in info.items() if k != "ids"})


def data(name):
    import torch

    info = read(WORK / (name + ".json"))
    path = WORK / (name + ".npz")
    if digest(path) != info["sha"]:
        raise ValueError("Stale training set")
    with np.load(path) as a:
        x = torch.from_numpy(a["x"]).permute(0, 3, 1, 2)
        y = torch.from_numpy(a["y"])
        runs = a["runs"]
        green = a["green"]
    if not np.isfinite(y.numpy()).all():
        raise ValueError("Invalid profile")
    return info, x, y, runs, green


def fit(epochs):
    import time

    import torch
    from torch.nn import functional as fn

    torch.manual_seed(3103)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(device)
    train, x, y, runs, green = data("train")
    cal, v, t, c, h = data("calibration")
    split = split_check()
    if set(train["ids"]) & set(cal["ids"]) or any(
        s["split"] != split[k] for k, s in [("train", train), ("calibration", cal)]
    ):
        raise ValueError("Shared or changed roofs")
    OUT.mkdir(exist_ok=True, parents=True)
    net = make_net().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.002)
    size = 48
    batch = 190
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=epochs, steps_per_epoch=batch, pct_start=0.1
    )
    weight = torch.from_numpy(np.where(green > 0.10, 2.5, 1.0) * np.where(runs >= 3, 1.55, 1.0))
    rng = np.random.default_rng(19301)
    grid = (torch.arange(N, device=device, dtype=torch.float32) + 0.5 - N / 2)[None, :, None] * DY
    best = 1.0e8
    for epoch in range(epochs):
        start = time.monotonic()
        net.train()
        indices = torch.multinomial(weight, batch * size, replacement=True).reshape(batch, size)
        for ids in indices:
            z = x[ids].to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255
            truth = y[ids].to(device)
            if rng.random() < 0.5:
                z = z.flip(-1)
                truth = truth.flip(-1)
            if rng.random() < 0.75:
                change = torch.rand(size, 3, 1, 1, device=device) * 0.3 + 0.85
                z[:, :3] = (z[:, :3] * change).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            pred = net(z)
            distance = abs(grid - truth[:, None])
            target = fn.softmax(-0.5 * (distance / 0.20).square(), 1)
            loss = (
                -(fn.log_softmax(pred, 1) * target).sum(1)
                + 0.35 * (fn.softmax(pred, 1) * distance).sum(1)
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            probs = []
            for xs in v.split(size):
                probs.append(
                    net(xs.to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255)
                    .softmax(1)
                    .cpu()
                )
            prob = torch.cat(probs)
            err = abs((prob * grid.cpu()).sum(1) - t).mean(1).numpy()
            err0 = t.abs().mean(1).numpy()
            groups = [c == 1, c == 2, c >= 3, (c >= 2) & (h > 0.1)]
            val = [float(err[mask].mean()) for mask in groups]
            score = 2 * val[0] + sum(val[1:])
            print(
                epoch + 1,
                round(time.monotonic() - start, 1),
                [round(z, 3) for z in val],
                round(score, 4),
                flush=True,
            )
            if score < best:
                best = score
                store = OUT / "profile.npz"
                np.savez_compressed(
                    store, **{k: z.detach().cpu().numpy() for k, z in net.state_dict().items()}
                )
                metrics = dict(
                    train={k: z for k, z in train.items() if k != "ids"},
                    calibration={k: z for k, z in cal.items() if k != "ids"},
                    epoch=epoch + 1,
                    seed=3103,
                    sha=digest(store),
                    earlier=digest(PREVIOUS / "model.json"),
                    validation={
                        k: dict(n=int(mask.sum()), before=float(err0[mask].mean()), after=m)
                        for k, mask, m in zip(
                            ("straight", "pair", "steps", "foliage"), groups, val, strict=True
                        )
                    },
                )
                write(OUT / "model.json", metrics)


def weights():
    import torch

    info = read(OUT / "model.json")
    store = OUT / "profile.npz"
    if digest(store) != info["sha"] or digest(PREVIOUS / "model.json") != info["earlier"]:
        raise ValueError("Wrong profile model")
    net = make_net()
    with np.load(store) as a:
        net.load_state_dict({k: torch.from_numpy(a[k]) for k in a.files})
    net.limits = info.get("limits")
    return net.eval().to(memory_format=torch.channels_last)


def calibrate():
    """Freeze rejection thresholds using only straight calibration sides."""
    import torch

    from ..roof_step_chain import profiles, signal, summary

    torch.set_num_threads(3)
    model = read(OUT / "model.json")
    if digest(WORK / "calibration.npz") != model["calibration"]["sha"]:
        raise ValueError("Calibration data changed")
    net = weights()
    if torch.backends.mps.is_available():
        net.to("mps")
    with np.load(WORK / "calibration.npz") as a:
        windows = a["x"][a["runs"] == 1]
    scores = np.array(
        [
            signal(*summary(p))
            for batch in np.array_split(windows, len(windows) // 48 + 1)
            for p in profiles(net, batch)
        ]
    )
    # With only one measured return, use the higher rejection threshold.
    model["limits"] = dict(
        n=len(scores), two=float(np.quantile(scores, 0.99)), one=float(np.quantile(scores, 0.999))
    )
    print(model["limits"])
    write(OUT / "model.json", model)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "fit", "calibrate"])
    p.add_argument("--epochs", type=int, default=14)
    args = p.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "calibrate":
        calibrate()
    else:
        fit(args.epochs)

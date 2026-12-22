"""Teach the eave detector to recognise transverse returns and where they end.

Only existing training and calibration chips enter this program. Ground-truth
depth along a side comes from native surveyed runs, including those beneath
vegetation. All caches are bound to the profile weights and the roof splits.
"""

import argparse
import time

import numpy as np

from ..roof_step_chain import profiles
from .train_step_chain import OUT as PRIOR
from .train_step_chain import WORK as CACHE
from .train_step_chain import digest, read, split_check, write
from .train_step_chain import weights as profile_net

OUT = PRIOR / "turns"
WORK = CACHE / "turns"


def device():
    import torch

    torch.set_num_threads(3)
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sources():
    model = read(PRIOR / "model.json")
    splits = split_check()
    selected = set()
    for name in ("train", "calibration"):
        info = read(CACHE / (name + ".json"))
        if (
            splits[name] != info["split"]
            or info["sha"] != model[name]["sha"]
            or len(set(info["ids"])) != info["roofs"]
            or selected.intersection(info["ids"])
        ):
            raise ValueError("Stale or overlapping splits")
        selected.update(info["ids"])
    return model


def prepare():
    model = sources()
    WORK.mkdir(exist_ok=True, parents=True)
    net = profile_net().to(device())
    for name in ("train", "calibration"):
        path = CACHE / (name + ".npz")
        if digest(path) != model[name]["sha"]:
            raise ValueError("Changed training chips")
        with np.load(path) as a:
            x = a["x"]
        cache = WORK / (name + ".npy")
        # Log probabilities preserve small secondary peaks behind canopy.
        probs = np.lib.format.open_memmap(cache, dtype="f2", mode="w+", shape=(len(x), 112, 80))
        for i in range(0, len(x), 48):
            probs[i : i + 48] = np.maximum(-16, np.log(profiles(net, x[i : i + 48]) + 1.0e-8))
            if i % 2400 == 0:
                print(name, i, len(x))
        probs.flush()
        write(
            WORK / (name + ".json"),
            dict(source=model[name]["sha"], weights=model["sha"], sha=digest(cache)),
        )
        print(name, "prepared")


def data(name):
    import torch

    from ..roof_turns import labels

    cache = WORK / (name + ".npy")
    info = read(WORK / (name + ".json"))
    path = CACHE / (name + ".npz")
    prior = read(PRIOR / "model.json")
    if (
        digest(cache) != info["sha"]
        or info["weights"] != prior["sha"]
        or info["source"] != digest(path)
        or prior[name]["sha"] != info["source"]
    ):
        raise ValueError("Wrong profile inputs")
    logp = np.load(cache)
    with np.load(path) as d:
        x, y, num, green = d["x"], d["y"], d["runs"], d["green"]
    changes = np.diff(y, axis=1)
    steps = (num >= 3) & ((changes.min(1) > -0.18) | (changes.max(1) < 0.18))
    if not (np.isfinite(y).all() and np.isfinite(logp).all()):
        raise ValueError("Invalid side data")
    return (
        torch.from_numpy(x).permute(0, 3, 1, 2),
        torch.from_numpy(logp),
        torch.from_numpy(y),
        torch.from_numpy(labels(y)),
        num,
        green,
        steps,
    )


def fit(epochs=10):
    import torch
    from torch.nn import functional as f

    from ..roof_turns import DY, N, make_turn_net

    dev = device()
    print("Device", dev)
    torch.manual_seed(27286)
    rng = np.random.default_rng(6760)
    previous = sources()
    x, lp, y, z, num, green, steps = data("train")
    v, vlp, vy, vz, vnum, vgreen, vsteps = data("calibration")
    print(
        "Training windows",
        len(x),
        "turns",
        (abs(np.diff(y.numpy(), axis=1)) > 0.23).sum(),
        "multiple successive",
        steps.sum(),
    )
    net = make_turn_net().to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.003)
    batch = 112
    size = 64
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=epochs, steps_per_epoch=batch, pct_start=0.16
    )
    weight = torch.from_numpy(
        np.where(green > 0.1, 1.55, 1.0) * np.where(steps, 3.5, np.where(num >= 3, 1.8, 1.0))
    )
    grid = (torch.arange(N, device=dev, dtype=torch.float32) + 0.5 - N / 2)[None, :, None] * DY
    best = float("inf")
    OUT.mkdir(exist_ok=True, parents=True)

    def loss_components(pred, target, marks):
        line, returning, corner = pred
        dist = abs(grid - target[:, None])
        prob = f.softmax(line, 1)
        weight = f.softmax(-0.5 * (dist / 0.225).square(), 1)
        main = (-(f.log_softmax(line, 1) * weight).sum(1) + 0.36 * (prob * dist).sum(1)).mean(1)

        def sparse(score, b, w):
            return ((1 - b) * f.softplus(score) + w * b * f.softplus(-score)).mean((1, 2))

        return main, sparse(returning, marks[:, 0], 18), sparse(corner, marks[:, 1], 38)

    def to(data, ids):
        return data[ids].to(device=dev, dtype=torch.float32)

    for epoch in range(epochs):
        start = time.monotonic()
        net.train()
        for idx in torch.multinomial(weight, batch * size, True).reshape(batch, size):
            chip, prior, truth, marks = (
                to(x, idx) / 255.0,
                to(lp, idx),
                to(y, idx),
                to(z, idx) / 255.0,
            )
            if rng.random() < 0.5:
                chip, prior, truth, marks = (item.flip(-1) for item in (chip, prior, truth, marks))
            chip[:, :3] = (
                chip[:, :3] * (0.88 + 0.24 * torch.rand(size, 3, 1, 1, device=dev))
            ).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            a, b, c = loss_components(net(chip, prior), truth, marks)
            loss = (a + 2 * b + 2.5 * c).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        net.eval()
        parts = []
        with torch.inference_mode():
            for j in range(0, len(v), size):
                ids = slice(j, j + size)
                truth, marks = to(vy, ids), to(vz, ids) / 255.0
                pred = net(to(v, ids) / 255.0, to(vlp, ids))
                _, b, c = loss_components(pred, truth, marks)
                err = abs((pred[0].softmax(1) * grid).sum(1) - truth).mean(1)
                parts.append(torch.stack((b, c, err), dim=1).cpu().numpy())
        val = np.vstack(parts)
        score = float(
            (val[:, 0] + val[:, 1]).mean() + 0.7 * val[vsteps, 2].mean() + val[vnum == 1, 2].mean()
        )
        print(
            epoch + 1,
            round(time.monotonic() - start, 1),
            round(score, 4),
            "line error",
            np.round(
                [val[vnum == 1, 2].mean(), val[vsteps, 2].mean(), val[vgreen > 0.1, 2].mean()], 3
            ),
        )
        if score < best:
            best = score
            path = OUT / "returns.npz"
            np.savez_compressed(
                path, **{k: t.detach().cpu().numpy() for k, t in net.state_dict().items()}
            )
            write(
                OUT / "model.json",
                dict(
                    weights=digest(path),
                    parent=digest(PRIOR / "model.json"),
                    epoch=epoch + 1,
                    scheduled=epochs,
                    training=previous["train"],
                    calibration=previous["calibration"],
                    turns=int((abs(np.diff(y.numpy(), axis=1)) > 0.23).sum()),
                    multiple=int(steps.sum()),
                    selection=score,
                ),
            )


def weights():
    import torch

    from ..roof_turns import make_turn_net

    model = read(OUT / "model.json")
    path = OUT / "returns.npz"
    if model["parent"] != digest(PRIOR / "model.json") or digest(path) != model["weights"]:
        raise ValueError("Stale turn model")
    net = make_turn_net()
    with np.load(path) as states:
        net.load_state_dict({k: torch.from_numpy(states[k]) for k in states.files})
    return net.eval().to(memory_format=torch.channels_last)


def calibrate():
    from ..roof_turns import Y, solve, strength, turn_fields

    dev = device()
    sources()
    net = weights().to(dev)
    info = read(OUT / "model.json")
    cal = read(WORK / "calibration.json")
    path = WORK / "calibration.npy"
    if (
        cal["weights"] != read(PRIOR / "model.json")["sha"]
        or cal["sha"] != digest(path)
        or digest(CACHE / "calibration.npz") != cal["source"]
    ):
        raise ValueError("Stale calibration")
    with np.load(CACHE / "calibration.npz") as d:
        x, y, runs, green = d["x"], d["y"], d["runs"], d["green"]
    lp = np.load(path)
    fields = np.concatenate(
        [turn_fields(net, x[j : j + 48], lp[j : j + 48]) for j in range(0, len(x), 48)]
    )
    # Use every intact side, at a range of sampling widths. Reject
    # evidence weaker than the strongest false pair on calibration.
    strongest = []
    for field in fields[runs == 1]:
        score = 0.0
        if field[1].max() > 0.45:
            for width in [4.0, 7.0, 12.0, 24.0]:
                trial = solve(field, width)
                if trial and trial[1]["gain"] >= 15:
                    score = max(score, strength(trial[1]))
        strongest.append(score)
    info["limit"] = max(strongest)
    info["straight"] = len(strongest)
    err0 = abs((np.exp(lp.astype(float)) * Y[None, :, None]).sum(1) - y).mean(1)
    err1 = abs((fields[:, 0] * Y[None, :, None]).sum(1) - y).mean(1)
    info["profileErrors"] = {}
    for name, mask in [
        ("straight", runs == 1),
        ("threeOrMore", runs >= 3),
        ("green", (runs >= 2) & (green > 0.1)),
    ]:
        info["profileErrors"][name] = dict(
            n=int(mask.sum()), before=float(err0[mask].mean()), after=float(err1[mask].mean())
        )
    write(OUT / "model.json", info)
    print(info["limit"], info["profileErrors"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "fit", "calibrate"])
    args = p.parse_args()
    {"prepare": prepare, "fit": fit, "calibrate": calibrate}[args.action]()

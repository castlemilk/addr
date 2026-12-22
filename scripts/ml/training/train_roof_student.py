"""Fit a multi-task model and matching no-height control on exactly the same image stream."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .. import roof_student_network as network
from .student_roof_data import DEST, WORK, digest, prev, read, write


def train(name, seed, use_height, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    spec = read(DEST / "teaching.json")
    if spec["split"] != digest(prev.WORK / "fit.json"):
        raise ValueError("Changed development set")
    photos = []
    targets = []
    ids = set()
    for t, key in spec["parts"].items():
        f = WORK / "fit" / (t + ".npz")
        if digest(f) != key:
            raise ValueError("Changed teaching examples")
        with np.load(f) as data:
            photos.append(data["x"])
            targets.append(data["y"])
            ids.update(data["ids"].tolist())
    x = np.vstack(photos)
    y = np.vstack(targets)
    del photos, targets
    win = np.minimum(y[:, 0], y[:, 1]) >= 0.65
    extended = (y[:, 0] >= 0.65) & ~win
    negative = y[:, 0] < 0.65
    # Sample partly covered roofs too. No validation or evaluation data are used here.
    target = np.c_[win.astype("f4"), y]
    print(name, device, len(ids), len(x), int(win.sum()), int(extended.sum()), flush=True)
    net = network.Student().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.01)
    log = []
    for epoch in range(16):
        order = np.r_[
            rng.choice(np.where(win)[0], 2304),
            rng.choice(np.where(extended)[0], 1536),
            rng.choice(np.where(negative)[0], 14592, replace=False),
        ]
        rng.shuffle(order)
        if epoch in (9, 13):
            for p in opt.param_groups:
                p["lr"] *= 0.3
        for batch in np.split(order, 96):
            rgb = torch.from_numpy(x[batch]).to(device)
            labels = torch.from_numpy(target[batch]).to(device)
            z = labels[:, 13:].view(-1, 8, 8)
            if rng.random() < 0.5:
                rgb = rgb.flip(2)
                z = z.flip(2)
            # Mild per-frame exposure and white balance changes only on training frames.
            light = rng.uniform(0.86, 1.14, (len(rgb), 1, 1, 1)).astype("f4")
            bias = rng.normal(0, 3, (len(rgb), 1, 1, 3)).astype("f4")
            rgb = (
                rgb * torch.from_numpy(light).to(device) + torch.from_numpy(bias).to(device)
            ).clamp(0, 255)
            logits, plane = net(rgb)
            cls = F.binary_cross_entropy_with_logits(
                logits[:, 0].contiguous(), labels[:, 0].contiguous()
            )
            fractions = F.binary_cross_entropy_with_logits(
                logits[:, 1:3].contiguous(), labels[:, 1:3].contiguous().clamp(0, 1)
            )
            shape = F.binary_cross_entropy_with_logits(logits[:, 3:], labels[:, 3:13])
            dense = F.smooth_l1_loss(plane.contiguous(), z.contiguous(), beta=0.18)
            loss = cls + 0.55 * fractions
            if use_height:
                loss = loss + 1.5 * shape + 2 * dense
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        log.append([float(t.item()) for t in (cls, shape, dense)])
        if epoch % 4 == 3:
            print(name, epoch + 1, log[-1], flush=True)
    file = DEST / (name + ".npz")
    np.savez_compressed(file, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    test = x[:24]
    np.testing.assert_allclose(
        network.predict(net.eval(), test),
        network.predict(network.restore(file, device), test),
        rtol=1e-4,
        atol=1e-5,
    )
    write(
        DEST / (name + ".json"),
        dict(
            buildings=len(ids),
            views=len(x),
            positives=int(win.sum()),
            seed=seed,
            heights=use_height,
            loss=log,
            teaching=digest(DEST / "teaching.json"),
            weights=digest(file),
            network=digest(Path(network.__file__)),
            source=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for name, seed, teach in [
        ("student", 211, True),
        ("control", 211, False),
        ("repeat", 773, True),
    ]:
        train(name, seed, teach, device)

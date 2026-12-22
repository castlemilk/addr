"""Learn the physical profile from laser targets only, with no reweighting by survey outcome."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .. import roof_student_network as net
from .student_roof_data import DEST, WORK, digest, prev, read, write


def run():
    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(12311)
    rng = np.random.default_rng(12311)
    docs = read(DEST / "teaching.json")
    if set(docs["parts"]) != {r[0] for r in prev.manifest("fit")}:
        raise ValueError("Must use training tiles")
    images = []
    depth = []
    for t, key in docs["parts"].items():
        f = WORK / "fit" / (t + ".npz")
        if digest(f) != key:
            raise ValueError("Bad sample")
        with np.load(f) as a:
            images.append(a["x"])
            depth.append(a["y"][:, 2:])
    X = torch.from_numpy(np.vstack(images)).to(device)
    Y = torch.from_numpy(np.vstack(depth)).to(device)
    model = net.Student().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.03)
    for epoch in range(18):
        if epoch in (11, 15):
            optimizer.param_groups[0]["lr"] *= 0.25
        for b in np.array_split(rng.permutation(len(X)), 128):
            idx = torch.tensor(b, device=device)
            pixels = X.index_select(0, idx)
            target = Y.index_select(0, idx)
            grid = target[:, 10:].reshape(-1, 8, 8)
            if rng.random() < 0.5:
                pixels = pixels.flip(2)
                grid = grid.flip(2)
            amp = torch.as_tensor(
                rng.uniform(0.7, 1.3, (len(b), 1, 1, 1)).astype("f4"), device=device
            )
            shift = torch.as_tensor(rng.normal(0, 6, (len(b), 1, 1, 3)).astype("f4"), device=device)
            out, h = model((pixels * amp + shift).clamp(0, 255))
            # The first three code outputs are joint physical checks, not mask matches.
            t = target[:, :10]
            joint = torch.stack(
                [t[:, 0] * t[:, 1], t[:, 4] * t[:, 3], t[:, 0] * t[:, 6] * (1 - t[:, 2])], dim=1
            )
            loss1 = F.binary_cross_entropy_with_logits(out, torch.cat([joint, t], dim=1))
            loss2 = F.smooth_l1_loss(h.contiguous(), grid.contiguous(), beta=0.15)
            loss = loss1 + 0.6 * loss2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 3 == 2:
            print(epoch + 1, float(loss1.item()), float(loss2.item()))
    file = DEST / "laser.npz"
    np.savez_compressed(
        file, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )
    write(
        DEST / "laser.json",
        dict(
            model=digest(file),
            data=digest(DEST / "teaching.json"),
            seed=12311,
            network=digest(Path(net.__file__)),
            trainer=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()

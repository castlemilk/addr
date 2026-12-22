"""Learn a second opinion from a photograph of the whole ridge, including its opposite end."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from ..vicmap_ridge_continuation import path, sample
from . import learn_canopy_endpoints as learn

OUT, WORK = learn.OUT, learn.WORK


def view(frame, points, end, distance):
    p = points * frame.g
    o = p[end]
    axis = o - p[1 - end]
    length = np.linalg.norm(axis)
    u = axis / length
    n = u[::-1] * [-1, 1]
    rim = np.asarray(frame.roof.exterior.coords)
    width = np.clip(0.5 * np.ptp((rim - o) @ n) + 2.3, 4.5, 14)
    # Both hypotheses occupy fixed rows, while the opposite end and the entire
    # incoming ridge stay visible. A tree is an observation channel in its own right.
    ds = np.r_[
        np.linspace(-length - 2.8, -length, 8, endpoint=False),
        np.linspace(-length, 0, 24, endpoint=False),
        np.linspace(0, distance, 14, endpoint=False),
        np.linspace(distance, distance + 3.0, 10),
    ]
    xy = (o + ds[:, None, None] * u + np.linspace(-width, width, 48)[None, :, None] * n) / frame.g
    rgba = [sample(frame.color[:, :, k], xy) for k in range(3)]
    valid = ((xy > 0.5) & (xy < frame.size - 1.5)).all(-1)
    data = np.stack(
        [
            *rgba,
            sample(frame.foliage, xy),
            sample(frame.mask, xy),
            (sample(frame.material, xy) + 1) * 0.5,
            valid,
        ],
        axis=0,
    )
    return np.rint(255 * data).clip(0, 255).astype(np.uint8)


def collect(job):
    role, r, split, cases = job
    cv2.setNumThreads(1)
    im, roof, g = learn.old.fit.field.photo_roof(role, r)
    marks = learn.old.fit.field.labels(role, r) if split in ("train", "dev") else r["internalLines"]
    items = {(c["key"], c["group"]): c for c in cases}
    images, rows = [], []

    def collect_view(key, group, pic, shape, points, end):
        c = items.get((key, group))
        if not c:
            return
        ops = [
            (i, q) for i, q in enumerate(c["options"]) if q["mode"] in ("mapped", "photographed")
        ]
        if not ops:
            return
        frame = learn.Wing(pic, shape, g)
        for i, q in ops:
            images.append(view(frame, points, end, q["d"]))
            rows.append(
                (key, group, i, q["d"], q["error"], c["startError"], 1 / len(ops), q["mode"])
            )

    phase = learn.PHASE.get(split, learn.PHASE["fresh"])
    for key, group, pic, cut, lines, end, truth in learn.cases.stimuli(
        im, roof, g, marks, r["id"], role.startswith("ch-"), phase
    ):
        points = path(lines[0])
        collect_view(key, group, pic, cut, points, end)
        if group not in ("covered", "beside") or split == "original":
            continue
        seed = learn.old.trials.seed("registration/" + phase + "/" + key)
        p = points.copy()
        if seed % 2 == 0:
            delta = truth - p[end]
            u = delta / np.linalg.norm(delta)
            shape = learn.cases.stepped_outline(cut, p[end], u, delta, g)
            if shape.is_valid and shape.geom_type == "Polygon":
                blocked = learn.old.trials.canopy(
                    im, truth, u, g, np.random.default_rng(seed + 1), group == "covered"
                )
                full = p.copy()
                full[end] = truth
                collect_view(key, "unshifted-stop", blocked, shape, full, end)
        if seed % 3 != 0:
            rng = np.random.default_rng(seed)
            u = p[end] - p[1 - end]
            shift = u / np.linalg.norm(u) * rng.choice([-1, 1]) * rng.uniform(0.28, 0.78) / g
            arr = np.asarray(pic)
            shifted = cv2.warpAffine(
                arr,
                np.float64([[1, 0, shift[0]], [0, 1, shift[1]]]),
                arr.shape[1::-1],
                borderMode=cv2.BORDER_REFLECT,
            )
            collect_view(key, "offset-eave", Image.fromarray(shifted), cut, p, end)
    if split in ("train", "dev") and role != "ch-eave-fit":
        import json

        base = json.loads(str(learn.old.fit.pack(role, r)["base"]))
        for c in cases:
            if c["group"] == "natural":
                i, j = map(int, c["key"].split("/")[-2:])
                collect_view(c["key"], "natural", im, roof, path(base[i]), j)
    return rows, np.asarray(images, dtype=np.uint8)


def dataset(split):
    import pickle

    folder = WORK / ("photos-" + learn.prior.sha(Path(__file__))[:12] + "-" + learn.cache_key())
    dest = folder / (split + ".pkl")
    if dest.exists():
        with dest.open("rb") as f:
            return pickle.load(f)
    if split == "confirmation":
        ids = {r["id"] for r in learn.roster.known("confirmation/enrollment.json")}
        group = [
            ("ch-eave-confirm", r)
            for r in learn.cases.corpus.records(learn.cases.corpus.SURVEY / "test.jsonl")
            if r["id"] in ids
        ]
    else:
        group = learn.cases.groups()[split]
        if split == "train":
            group = group + learn.extra_training()
    data = {r["id"]: r["data"] for r in learn.data(split)}
    jobs = [(k, r, split, data[r["id"]]) for k, r in group]
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        results = [v for v in pool.map(collect, jobs, chunksize=3) if len(v[0])]
    rows = [q for subset, _ in results for q in subset]
    photos = np.concatenate([v for _, v in results])
    with dest.with_suffix(".tmp").open("wb") as f:
        pickle.dump((rows, photos), f, protocol=5)
    dest.with_suffix(".tmp").replace(dest)
    return rows, photos


class WingClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        stages = []
        for a, b in ((7, 16), (16, 24), (24, 40), (40, 48)):
            stages.extend((nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(4, b), nn.SiLU()))
        self.encoder = nn.Sequential(
            *stages,
            nn.Flatten(),
            nn.Linear(48 * 4 * 3, 64),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.encoder(x)


def train():
    rows, photos = dataset("train")
    torch.manual_seed(57503)
    torch.set_num_threads(2)
    rng = np.random.default_rng(57503)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = WingClassifier().to(device)
    x = torch.from_numpy(photos).to(device)
    y = torch.tensor(
        [r[4] <= max(0.57, 0.35 * r[5]) and r[5] - r[4] > 0.22 for r in rows],
        dtype=torch.float32,
        device=device,
    )
    fold = torch.tensor([r[1] != "false-crease" for r in rows], dtype=torch.float32, device=device)
    known = torch.tensor([r[1] != "natural" for r in rows], dtype=torch.float32, device=device)
    w = torch.tensor(
        [
            r[6] * (1.5 if r[1] in ("true-stop", "unshifted-stop", "false-crease") else 1.0)
            for r in rows
        ],
        dtype=torch.float32,
        device=device,
    )
    stopped = {
        (r[0], round(r[3], 3)): i
        for i, r in enumerate(rows)
        if r[1] == "true-stop" and r[7] == "mapped"
    }
    twins = [
        (i, stopped[r[0], round(r[3], 3)])
        for i, r in enumerate(rows)
        if r[1] in ("covered", "beside")
        and r[7] == "mapped"
        and r[4] < 0.50
        and (r[0], round(r[3], 3)) in stopped
    ]
    pairs = torch.tensor(twins, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.024)
    for epoch in range(19):
        net.train()
        for batch in np.array_split(
            rng.permutation(len(rows)), max(1, int(np.ceil(len(rows) / 104)))
        ):
            idx = torch.from_numpy(batch).to(device)
            pair = pairs[torch.from_numpy(rng.integers(len(twins), size=18)).to(device)]
            together = torch.cat((idx, pair[:, 0], pair[:, 1]))
            img = x[together].float() / 255
            if rng.random() < 0.5:
                img = img.flip(-1)
            img[:, :3] = (img[:, :3] * rng.uniform(0.86, 1.14) + rng.uniform(-0.045, 0.045)).clamp(
                0, 1
            )
            pred = net(img)
            s = pred[: len(idx)]
            loss = F.binary_cross_entropy_with_logits(s[:, 0], y[idx], weight=w[idx])
            loss += 0.48 * F.binary_cross_entropy_with_logits(
                s[:, 1], fold[idx], weight=known[idx] * w[idx]
            )
            pos, neg = pred[len(idx) :, 0].chunk(2)
            loss += 0.55 * F.softplus(0.3 + neg - pos).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (10, 15):
            for group in opt.param_groups:
                group["lr"] *= 0.45
    np.savez_compressed(
        OUT / "whole-wing-photo.npz", **{k: v.cpu().numpy() for k, v in net.state_dict().items()}
    )
    learn.cases.corpus.save(
        OUT / "whole-wing-photo.json",
        dict(
            photos=len(rows),
            pairs=len(twins),
            epochs=19,
            roofs=len({r[0].split("/")[0] for r in rows}),
            weights=learn.prior.sha(OUT / "whole-wing-photo.npz"),
            geometry=learn.prior.sha(OUT / "training.json"),
            source=learn.prior.sha(Path(__file__)),
        ),
    )
    print("Whole-wing photographs", len(rows), len(twins), "matched comparisons", flush=True)


@lru_cache(maxsize=1)
def model():
    card = learn.old.read(OUT / "whole-wing-photo.json")
    if card["weights"] != learn.prior.sha(OUT / "whole-wing-photo.npz") or card[
        "source"
    ] != learn.prior.sha(Path(__file__)):
        raise ValueError("Whole-wing photograph classifier changed")
    torch.set_num_threads(1)
    net = WingClassifier().eval()
    with np.load(OUT / "whole-wing-photo.npz", allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return net


def score(photos):
    net = model()
    out = []
    with torch.inference_mode():
        for i in range(0, len(photos), 128):
            x = torch.from_numpy(np.stack(photos[i : i + 128])).float() / 255
            out.extend(torch.sigmoid((net(x) + net(x.flip(-1))) * 0.5).numpy())
    return np.asarray(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "dev"))
    if p.parse_args().mode == "train":
        train()
    else:
        dataset("dev")

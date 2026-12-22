"""Learn which distant roof junction belongs to a given endpoint using competing spans."""

import argparse
import hashlib
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import roof_line_field as field
from . import drainage_roof_samples as aerial
from . import pitch_junction_data as older
from . import roof_line_field_data as original
from .endpoint_choice_data import OUT, WORK
from .small_eave_returns import digest, read, write
from .train_roof_line_field import LineField

N = field.SIZE
PACK = 6


def development():
    mined_path = WORK / "mined.json"
    assert digest(mined_path) == read(OUT / "mining.json")["records"]
    mined = {r["id"]: r for r in read(mined_path)}
    rank = {r["id"] for r in read(aerial.WORK / "rankfit/inputs.json")}
    rank.update(r["id"] for r in read(aerial.WORK / "fit/inputs.json") if hash_id(r["id"]) % 4 == 0)
    rows = []
    images = []

    def add(r, x, tile):
        rows.append({**r, "tile": tile})
        images.append(x)

    for tile, s in sorted(read(older.OUT / "development.json").items()):
        path = original.WORK / (tile + ".npz")
        spans = older.WORK / (tile + "-spans.json")
        assert digest(path) == s["parent"] and digest(spans) == s["spans"]
        metadata = read(original.WORK / (tile + ".json"))
        with np.load(path) as data:
            xs = data["x"]
        for r, old, x in zip(read(spans), metadata, xs, strict=True):
            assert r["id"] == old["id"]
            if r["id"] not in mined:
                add(dict(id=r["id"], g=old["g"], refs=r["spans"] + [[]], hard=[]), x, tile)
    for uid, r in mined.items():
        file = WORK / "mined" / (uid + ".npz")
        assert digest(file) == r["image"]
        with np.load(file) as f:
            add(r, f["x"], r["tile"])
    for tile, s in sorted(read(OUT / "new-development.json").items()):
        data = WORK / (tile + "-chips.npz")
        refs = WORK / (tile + "-rows.json")
        assert digest(refs) == s["rows"] and digest(data) == s["chips"]
        with np.load(data) as f:
            xs = f["x"]
        for r, x in zip(read(refs), xs, strict=True):
            add(r, x, tile)
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows)
    for spec in read(OUT / "enrollment.json")["groups"].values():
        assert not ids.intersection(spec["ids"])
    assert not ids.intersection(r["id"] for r in read(aerial.WORK / "calibrate/inputs.json"))
    return rows, images, rank


def hash_id(uid):
    return int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)


def heat_targets(refs):
    maps = np.zeros((4, N, N), np.uint8)
    for k, segments in enumerate(refs[:2]):
        for a, b in np.rint(segments * 16).astype(int):
            for p in (a, b):
                cv2.circle(maps[k], tuple(p), 12, 255, -1, shift=4)
            cv2.line(maps[k + 2], tuple(a), tuple(b), 255, 1, cv2.LINE_AA, 4)
    for k in range(4):
        if maps[k].any():
            d = cv2.distanceTransform((maps[k] < 64).astype(np.uint8), cv2.DIST_L2, 5)
            maps[k] = np.uint8(np.rint(255 * np.exp(-0.5 * (d / (1.65 if k < 2 else 1.3)) ** 2)))
    return maps


def agreement(xy, refs, g):
    """Supervise the whole span, with an explicit penalty for stopping at the wrong node."""
    xy = xy.reshape(-1, 2, 2)
    q = (xy[:, 1] - xy[:, 0]) * g
    size = np.linalg.norm(q, axis=1)
    out = np.zeros((len(xy), 2), np.float32)
    for role, ref in enumerate(refs[:2]):
        if not len(ref):
            continue
        d = (ref[:, 1] - ref[:, 0]) * g
        length = np.linalg.norm(d, axis=1)
        diff = xy[:, None] - ref[None]
        flip = xy[:, None] - ref[None, :, ::-1]
        far = (
            np.minimum(np.linalg.norm(diff, axis=-1).max(2), np.linalg.norm(flip, axis=-1).max(2))
            * g
        )
        cosine = np.clip(abs(q @ d.T) / np.maximum(size[:, None] * length, 1e-6), 0, 1)
        offset = xy.mean(1)[:, None] - ref.mean(1)
        perpendicular = (
            abs(offset[:, :, 0] * d[:, 1] - offset[:, :, 1] * d[:, 0])
            * g
            / np.maximum(length, 1e-6)
        )
        angle = np.arccos(cosine)
        err = (
            (np.maximum(far - 0.18, 0) / (0.40 + 0.046 * length)) ** 2
            + (perpendicular / 0.44) ** 2
            + (angle / 0.17) ** 2
        )
        out[:, role] = np.exp(-0.5 * err).max(1)
    return out


def bags(row, image):
    rng = np.random.default_rng(hash_id(row["id"]))
    g = row["g"]
    refs = [np.asarray(s).reshape(-1, 2, 2) for s in row["refs"]]
    hard = np.asarray(row["hard"]).reshape(-1, 2, 2)
    contours, _ = cv2.findContours(image[:, :, 3].copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    corners = [
        cv2.approxPolyDP(c, max(1, 0.38 / g), True).reshape(-1, 2)
        for c in contours
        if cv2.contourArea(c) > 5
    ]
    ring = np.concatenate(corners) if corners else np.array([[64, 64], [30, 60], [90, 70]])
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    optical = cv2.createLineSegmentDetector().detect(gray)[0]
    optical = np.empty((0, 2, 2)) if optical is None else optical.reshape(-1, 2, 2)
    optical = optical[np.argsort(-np.linalg.norm(optical[:, 1] - optical[:, 0], axis=1))[:24]]
    nodes = np.concatenate(
        [ring, *(q.reshape(-1, 2) for q in refs), hard[:55].reshape(-1, 2), optical.reshape(-1, 2)]
    )
    groups = []

    def proposal(a, b, positive):
        delta = b - a
        px = np.linalg.norm(delta)
        if px * g < 0.64:
            return
        u = delta / px
        perp = np.array([-u[1], u[0]])
        # Add nearby plausible endpoints from the same physical roof, including old mistakes.
        dv = nodes - a
        lengths = np.linalg.norm(dv, axis=1)
        good = (
            (lengths > 0.5 * px)
            & (lengths < 1.75 * px)
            & (dv @ u > 0.43 * lengths)
            & (np.linalg.norm(nodes - b, axis=1) * g > 0.72)
        )
        choices = nodes[good]
        if not len(choices):
            choices = nodes[lengths * g > 0.85]
        if not len(choices):
            choices = np.stack((b + perp / g, b - u / g))
        anchor = a + rng.normal(0, min(0.8, 0.12 / g), 2)
        t = rng.uniform(0.48, 0.83) if rng.random() < 0.5 else rng.uniform(1.17, 1.52)
        ends = [
            b + rng.normal(0, min(0.85, 0.15 / g), 2),
            choices[rng.integers(len(choices))],
            a + t * delta,
            b + rng.choice([-1, 1]) * perp * rng.uniform(0.58, 1.8) / g,
            choices[rng.integers(len(choices))],
            a + delta * rng.uniform(0.7, 1.25) + perp * rng.uniform(-0.52, 0.52) * px,
        ]
        groups.append(
            (
                np.stack((np.repeat(anchor[None], PACK, axis=0), np.clip(ends, 0, N - 1)), axis=1),
                positive,
            )
        )

    for k, ref in enumerate(refs[:2]):
        for a, b in ref[:35]:
            for _ in range(2):
                proposal(a, b, k)
                proposal(b, a, k)
    distractors = np.concatenate((hard[:75], refs[2], optical))
    if len(distractors):
        for i in rng.choice(len(distractors), min(18, len(distractors)), replace=False):
            proposal(*distractors[i], -1)
    for _ in range(5):
        proposal(ring[rng.integers(len(ring))], nodes[rng.integers(len(nodes))], -1)
    if not groups:
        proposal(np.array([48.0, 64]), np.array([80.0, 64]), -1)
    xy = np.asarray([q for q, _ in groups], np.float32)
    y = agreement(xy, refs, g).reshape(len(xy), PACK, 2)
    return xy, y, np.array([k for _, k in groups]), heat_targets(refs)


class Comparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.station = nn.Sequential(nn.Linear(48, 24), nn.LayerNorm(24), nn.SiLU())
        self.compare = nn.Sequential(
            nn.Linear(17 * 24 + 2, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Linear(80, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

    def forward(self, strip, length):
        left, center, right = strip.unbind(dim=-2)
        h = self.station(torch.cat((center, (left + right) * 0.5, (left - right).abs()), dim=-1))
        f = self.compare(torch.cat((h.flatten(1), length), dim=1))
        b = self.compare(torch.cat((h.flip((1,)).flatten(1), length), dim=1))
        return (f + b) * 0.5


def strips(planes, points, g):
    b = len(planes)
    a = points[:, :, 0]
    diff = points[:, :, 1] - a
    px = diff.norm(dim=-1).clamp_min(0.001)
    direction = diff / px[:, :, None]
    normal = torch.stack((-direction[:, :, 1], direction[:, :, 0]), dim=-1)
    physical = px * g[:, None]
    positions = torch.linspace(0, 1, 13, device=points.device) * px[:, :, None]
    padding = points.new_tensor([0.95, 0.42])[None, None] / g[:, None, None]
    positions = torch.cat(
        (-padding.expand_as(positions[:, :, :2]), positions, px[:, :, None] + padding.flip((-1,))),
        dim=-1,
    )
    path = a[:, :, None] + positions[:, :, :, None] * direction[:, :, None]
    across = points.new_tensor([-0.56, 0, 0.56])[None, None, None, :, None]
    grid = path[:, :, :, None] + across * normal[:, :, None, None] / g[:, None, None, None, None]
    sampled = F.grid_sample(
        planes,
        grid.reshape(b, -1, 3, 2) * (2 / (N - 1)) - 1,
        align_corners=True,
        padding_mode="border",
    )
    return sampled.permute(0, 2, 3, 1).reshape(-1, 17, 3, 16), torch.stack(
        (physical / 12, px / 96), dim=-1
    ).reshape(-1, 2)


def transform(x, heat, xy, rng):
    turns = int(rng.integers(4))
    x, heat = torch.rot90(x, turns, (-2, -1)), torch.rot90(heat, turns, (-2, -1))
    for _ in range(turns):
        xy = torch.stack((xy[..., 1], N - 1 - xy[..., 0]), dim=-1)
    if rng.random() < 0.5:
        x, heat = x.flip((-1,)), heat.flip((-1,))
        xy = torch.stack((N - 1 - xy[..., 0], xy[..., 1]), dim=-1)
    x = x.clone()
    rgb = x[:, :3]
    if rng.random() < 0.45:
        rgb = F.interpolate(
            F.interpolate(
                rgb,
                scale_factor=float(rng.uniform(0.52, 0.91)),
                mode="bilinear",
                align_corners=False,
            ),
            size=(N, N),
            mode="bilinear",
            align_corners=False,
        )
    rgb = rgb * (0.72 + 0.59 * torch.rand((len(x), 3, 1, 1), device=x.device))
    grid = torch.linspace(-1, 1, N, device=x.device)
    if rng.random() < 0.53:
        c = torch.rand((3, len(x), 1, 1), device=x.device) * 2 - 1
        line = grid[None, None] * c[0] + grid[None, :, None] * c[1] + 0.7 * c[2]
        rgb = rgb * (
            1
            - (0.16 + 0.45 * torch.rand((len(x), 1, 1, 1), device=x.device))
            * torch.sigmoid(22 * line[:, None])
        )
    x[:, :3] = rgb.clamp(0, 1)
    if rng.random() < 0.26:
        mask = x[:, 3:]
        if rng.random() < 0.5:
            x[:, 3:] = F.max_pool2d(mask, 3, 1, 1)
        else:
            x[:, 3:] = 1 - F.max_pool2d(1 - mask, 3, 1, 1)
    return x, heat, xy


def objective(enc, head, x, heat, xy, y, g):
    source = enc(x)
    pred = head(*strips(source, xy.reshape(len(x), -1, 2, 2), g)).reshape_as(y)
    p = source[:, :4].sigmoid()
    dice = 1 - (2 * (p * heat).sum((0, 2, 3)) + 1) / (
        (p.square() + heat.square()).sum((0, 2, 3)) + 1
    )
    dense = (
        F.binary_cross_entropy_with_logits(source[:, :4], heat, weight=0.42 + 7 * heat)
        + 0.34 * dice.mean()
    )
    pair = F.binary_cross_entropy_with_logits(pred, y, weight=0.66 + 4.2 * y)
    # Compete only within the same anchored set. Several genuine branches may share an endpoint.
    quality = y.pow(4)
    present = quality.amax(2) > 0.35
    competition = -(quality * F.log_softmax(pred * 1.5, dim=2)).sum(2) / quality.sum(2).clamp_min(
        0.001
    )
    return 0.72 * dense + pair + 0.38 * (competition * present).sum() / present.sum().clamp_min(1)


def train(steps, batch):
    torch.manual_seed(81567)
    torch.set_num_threads(3)
    rng = np.random.default_rng(81567)
    rows, images, rank = development()
    cv2.setNumThreads(1)
    packed = [bags(r, x) for r, x in zip(rows, images, strict=True)]
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    heat = torch.from_numpy(np.stack([v[3] for v in packed]))
    del images
    scales = np.array([r["g"] for r in rows], np.float32)
    available = np.array([r["id"] not in rank for r in rows])
    val = available & np.array([hash_id(r["id"]) % 9 == 0 for r in rows])
    fit = available & ~val
    roles = np.array([[bool(r["refs"][k]) for k in (0, 1)] for r in rows])
    groups = [
        np.flatnonzero(fit & v) for v in (roles[:, 0], ~roles[:, 0] & roles[:, 1], ~roles.any(1))
    ]
    test = np.flatnonzero(val)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    def batch_data(ids, draw):
        points, ys = [], []
        for i in ids:
            xy, y, k, _ = packed[i]
            idx = []
            for role in (0, 0, 0, 1, 1, -1, -1):
                pool = np.flatnonzero(k == role)
                if not len(pool):
                    pool = np.arange(len(k))
                idx.append(draw.choice(pool))
            points.append(xy[idx])
            ys.append(y[idx])
        return (
            x[ids].to(device, dtype=torch.float32) / 255,
            heat[ids].to(device, dtype=torch.float32) / 255,
            torch.from_numpy(np.stack(points)).to(device),
            torch.from_numpy(np.stack(ys)).to(device),
            torch.from_numpy(scales[ids]).to(device),
        )

    enc = LineField()
    enc.head = nn.Conv2d(16, 12, 1)
    enc.load_state_dict(
        torch.load(older.WORK / "endpoint.pt", weights_only=True, map_location="cpu")
    )
    enc.eval()
    check = x[:1].float() / 255
    from .. import pitch_junction_spans as previous

    with torch.no_grad():
        np.testing.assert_allclose(
            enc(check).numpy(),
            previous.registered()[0].run(None, {"roof": check.numpy()})[0],
            atol=0.0005,
            rtol=0.0005,
        )
    old = enc.head
    enc.head = nn.Conv2d(16, 16, 1)
    with torch.no_grad():
        for i, j in enumerate([1, 7, 0, 6]):
            enc.head.weight[i] = old.weight[j]
            enc.head.bias[i] = old.bias[j]
    enc.to(device).train()
    head = Comparator().to(device)
    opt = torch.optim.AdamW(
        [{"params": enc.parameters()}, {"params": head.parameters()}], weight_decay=0.0005
    )
    counts = dict(
        total=len(rows),
        gradient=int(fit.sum()),
        validation=len(test),
        rankerReserved=len(rows) - int(available.sum()),
        valleyRoofs=int((fit & roles[:, 0]).sum()),
        surveyValleys=sum(len(rows[i]["refs"][0]) for i in np.flatnonzero(fit)),
        minedCompetingSegments=sum(len(rows[i]["hard"]) for i in np.flatnonzero(fit)),
        packs=sum(len(packed[i][0]) for i in np.flatnonzero(fit)),
    )
    print(counts, device, flush=True)
    write(
        OUT / "fit-splits.json",
        dict(
            gradient=[r["id"] for i, r in enumerate(rows) if fit[i]],
            validation=[rows[i]["id"] for i in test],
            ranker=sorted(rank),
        ),
    )
    best = np.inf
    history = []
    for t in range(steps):
        lr = min(1, (t + 1) / 35) * (0.10 + 0.90 * (1 + math.cos(t * math.pi / steps)) / 2)
        for group, rate in zip(opt.param_groups, (0.0008, 0.00125), strict=True):
            group["lr"] = lr * rate
        n = [batch // 2, batch // 4, batch - batch // 2 - batch // 4]
        ids = np.concatenate([rng.choice(p, q) for p, q in zip(groups, n, strict=True)])
        xx, hh, xy, yy, g = batch_data(ids, rng)
        xx, hh, xy = transform(xx, hh, xy, rng)
        opt.zero_grad(set_to_none=True)
        loss = objective(enc, head, xx, hh, xy, yy, g)
        loss.backward()
        opt.step()
        if (t + 1) % 150 == 0 or (t + 1) == steps:
            enc.eval()
            head.eval()
            draw = np.random.default_rng(90417)
            with torch.inference_mode():
                vals = [
                    float(objective(enc, head, *batch_data(chunk, draw)))
                    for chunk in np.array_split(test, math.ceil(len(test) / batch))
                ]
            metric = float(np.mean(vals))
            history.append([t + 1, round(metric, 6)])
            print(t + 1, round(metric, 5), flush=True)
            if metric < best:
                best = metric
                torch.save(
                    {
                        n: {k: v.detach().cpu() for k, v in net.state_dict().items()}
                        for n, net in (("enc", enc), ("head", head))
                    },
                    WORK / "best.pt",
                )
            enc.train()
            head.train()
    state = torch.load(WORK / "best.pt", weights_only=True, map_location="cpu")
    enc.cpu().eval()
    head.cpu().eval()
    enc.load_state_dict(state["enc"])
    head.load_state_dict(state["head"])
    paths = [WORK / "encoder.onnx", WORK / "pairs.onnx"]
    with torch.inference_mode():
        cam = enc(check)
        segments = torch.tensor([[[[20.0, 24.0], [74.0, 69.0]], [[36.0, 69.0], [53.0, 77.0]]]])
        strip, dist = strips(cam, segments, torch.tensor([0.17]))
        torch.onnx.export(
            enc,
            check,
            paths[0],
            input_names=["roof"],
            output_names=["fields"],
            opset_version=17,
            dynamo=False,
        )
        torch.onnx.export(
            head,
            (strip, dist),
            paths[1],
            input_names=["strip", "length"],
            output_names=["scores"],
            dynamic_axes={k: {0: "segments"} for k in ("strip", "length", "scores")},
            opset_version=17,
            dynamo=False,
        )
        np.testing.assert_allclose(
            cam.numpy(),
            field._session(paths[0], digest(paths[0])).run(None, {"roof": check.numpy()})[0],
            rtol=0.0005,
            atol=0.0005,
        )
        np.testing.assert_allclose(
            head(strip, dist).numpy(),
            field._session(paths[1], digest(paths[1])).run(
                None, {"strip": strip.numpy(), "length": dist.numpy()}
            )[0],
            rtol=0.0005,
            atol=0.0005,
        )
    write(
        OUT / "training.json",
        dict(
            **counts,
            seed=81567,
            steps=steps,
            batch=batch,
            parent=previous.registered()[2]["weights"],
            encoder=digest(paths[0]),
            pairs=digest(paths[1]),
            splits=digest(OUT / "fit-splits.json"),
            validationLoss=history,
        ),
    )
    print("Exported", paths, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch", type=int, default=24)
    args = p.parse_args()
    train(args.steps, args.batch)

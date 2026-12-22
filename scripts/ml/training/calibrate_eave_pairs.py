"""Choose the angular evidence cost without using any of the 190 archived outlines."""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import solve_eave_pairs as solve
from . import train_eave_pairs as train
from .capture_eave_pairs import OUT, digest, read, verify
from .infer_roof_decoder import development, measure
from .train_eave_observer import seal

NO_TILT = 1.0e6
RULES = OUT / "calibration.json"
MARGINS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, NO_TILT]


class Engine:
    def __init__(self):
        self.stats = train.prior.side.fit.load_stats()
        self.nets = {}
        fit = read(train.FIT)
        for tag in train.TAGS:
            if digest(train.MODELS / (tag + ".pt")) != fit["arms"][tag]["sha"]:
                raise ValueError("Weights")
            self.nets[tag] = train.load(tag)

    @torch.no_grad()
    def score(self, img, p, g, sha):
        x, _ = train.model.strips(img, train.prior.latent(img, sha, self.stats), p, g)
        return {k: m(torch.tensor(x)).numpy() for k, m in self.nets.items()}


def score_tilt(group, length, model):
    # Compare identical pixels on the diagonal vs the full endpoint grid. Static prior depends only on length.
    with torch.no_grad():
        z = torch.cat([model(u) for u in group[0].split(50)]).numpy()
    gt = group[1].numpy() * 0.1
    scaled = np.clip(length * 0.105, 0.12, 1.35)
    s = z - 0.5 * (solve.DIFF[None] / scaled[:, None, None]) ** 2
    best_diag = s.diagonal(axis1=1, axis2=2).argmax(1)
    best = s.reshape(len(z), -1).argmax(1)
    i, j = np.unravel_index(best, solve.DIFF.shape)
    gain = s.max((1, 2)) - s[np.arange(len(z)), best_diag, best_diag]
    d = solve.BINS[best_diag, None]
    tilted = solve.BINS[np.stack([i, j], 1)]
    rows = []
    for threshold in MARGINS:
        take = (gain >= threshold) & (i != j)
        pred = np.where(take[:, None], tilted, d)
        err = abs(pred - gt)
        rows.append(
            dict(turned=int(take.sum()), miss=int((err.max(1) > 0.35).sum()), mae=float(err.mean()))
        )
    return rows


def tune(engine, dev, length):
    all_trials = {}
    for tag, net in engine.nets.items():
        check = {k: score_tilt(v, length, net) for k, v in dev.items()}
        trials = [
            dict(floor=f, **{k: v[i] for k, v in check.items()}) for i, f in enumerate(MARGINS)
        ]
        safe = [
            r
            for r in trials
            if all(r[k]["miss"] <= trials[-1][k]["miss"] for k in ("intact", "parallel"))
        ]
        pick = min(
            safe,
            key=lambda r: (
                sum(r[k]["miss"] for k in dev),
                sum(r[k]["mae"] for k in dev),
                -r["floor"],
            ),
        )
        print(tag, "vs parallel", trials[-1], "choose", pick)
        all_trials[tag] = dict(chosen=pick, sweep=trials)
    return all_trials


def release(engine, margin):
    examples = []
    for key, kind, img, p, g, sha, target in development("calibration"):
        z = engine.score(img, p, g, sha)["joint"]
        # Test both native proposals and residuals after motion compensation.
        reg = solve.align(p, g, z)
        shift = reg["motion"] if reg else [0, 0]
        examples.append(
            (
                key,
                kind,
                p,
                g,
                img.shape[1::-1],
                target,
                solve.propose(p, g, z, [0, 0], margin),
                solve.propose(p, g, z, shift, margin),
            )
        )
    rows = []
    for floor in np.arange(0, 1.01, 0.05).tolist() + [1.01]:
        bad = []
        intact = []
        scores = []
        for k, t, p, g, size, y, raw, adj in examples:
            for mode, options in [("native", raw), ("residual", adj)]:
                q, _ = solve.fit(p, g, size, options, floor)
                m = measure(p, q, y, g)
                if m["falseAdd"] or m["falseCut"]:
                    bad.append([k, t, mode])
                if m["changed"] and t == "intact":
                    intact.append([k, mode])
                scores.append(m)
        rows.append(
            dict(
                floor=floor,
                bad=bad,
                intact=intact,
                misses=sum(m["maxM"] > 0.35 for m in scores),
                moved=sum(m["changed"] for m in scores),
                iou=float(np.mean([m["iou"] for m in scores])),
            )
        )
    safe = [r for r in rows if not r["bad"] and not r["intact"]]
    chosen = min(safe, key=lambda r: (r["misses"], -r["iou"], -r["floor"]))
    print("release", chosen)
    return dict(sweep=rows, chosen=chosen)


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    verify()
    engine = Engine()
    _, cal = train.inputs()
    tilt = tune(engine, train.validation(cal), cal[1].numpy())
    policy = release(engine, tilt["joint"]["chosen"]["floor"])
    deps = [Path(__file__), train.FIT, Path(solve.__file__), Path(development.__code__.co_filename)]
    seal(RULES, dict(tilt=tilt, policy=policy, files={str(f): digest(f) for f in deps}))


if __name__ == "__main__":
    main()

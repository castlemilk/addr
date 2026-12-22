"""Find unsupported recesses using imagery outside the prior contour and a soft locator."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from shapely.affinity import translate
from sklearn.ensemble import ExtraTreesClassifier

from .. import roof_surface_repair as repair
from . import blind_eave_realign as blind
from . import surfaces_eave_realign as earlier
from .reserve_eave_realign import OUT, SEED, WORK, check, data, digest, read, save, source

WEIGHTS = WORK / "recess.joblib"
FIT = OUT / "recess.json"
LOCK = OUT / "centre-lock.json"
PRED = WORK / "centre.json"


def centre_inputs(p, rgb):
    a = repair.mask(p, rgb.shape)
    m = blind.net.net.window(a, blind.SIZE)
    return blind.input_tensor(blind.net.net.warp(rgb, m, blind.SIZE)), m


@torch.inference_mode()
def fields(model, inputs):
    items = [centre_inputs(p, rgb) for p, rgb in inputs]
    x = blind.net.tensor([a for a, _ in items])
    z = torch.stack(
        [
            torch.rot90(model(torch.rot90(x, k, (-2, -1))), -k, (-2, -1)).sigmoid()
            for k in range(4)
        ]
    )
    y = torch.cat([z.mean(0), z.std(0)], dim=1).movedim(1, -1).cpu().numpy()
    return [(a, m) for a, (_, m) in zip(y, items, strict=True)]


def agreement(p, g, field, mat):
    # Estimate whole-roof disagreement before measuring overhang. Align the probability map
    # to the supplied perimeter, leaving the original polygon and reference frame intact.
    a = repair.transform(p, mat)
    scale = g / mat[0, 0]
    f = field[:, :, 0].copy()
    start = repair.mask(a, f.shape).astype("f")
    radius = int(np.clip(round(1.8 / scale), 2, 15))
    s = cv2.matchTemplate(np.pad(f, radius), start, cv2.TM_CCORR)
    d = np.indices(s.shape) - radius
    s -= start.sum() * 0.009 * (d**2).sum(0) * scale**2
    j, i = np.unravel_index(s.argmax(), s.shape)
    delta = np.array([i, j]) - radius
    gain = float((s[j, i] - s[radius, radius]) / max(start.sum(), 1))
    aligned = cv2.warpAffine(field, np.column_stack((np.eye(2), -delta)), f.shape[::-1])
    return aligned, delta / mat[0, 0], gain


def features(r, rgb, field, mat):
    p = source.poly(r["shapes"]["before"])
    g = r["g"]
    aligned, delta, gain = agreement(p, g, field, mat)
    reg = translate(p, *delta)
    upper, _ = repair.split(p, g, aligned, mat)
    full, q, quality, info = repair.propose(p, g, aligned, mat)
    vector = None
    if info:
        # Ask how much of the patch belongs to the roof in *both* plausible frames.
        remove = p - q
        pixels = repair.mask(repair.transform(p, mat), field.shape).astype(bool)
        selected = pixels & ~repair.mask(repair.transform(q, mat), field.shape).astype(bool)
        remain = pixels & ~selected
        lab = cv2.cvtColor(blind.net.net.warp(rgb, mat, blind.SIZE), cv2.COLOR_RGB2LAB).astype(
            "f"
        )
        if selected.sum() > 4 and remain.sum() > 10:
            values = [
                quality,
                info["depth"],
                info["share"],
                info["asym"],
                info["outside"],
                gain,
                np.linalg.norm(delta) * g,
                remove.area / p.area,
                remove.area * g * g,
                (q.length - p.length) * g,
                remove.length**2 / remove.area,
                (full - p).area / p.area,
                (p - full).area / p.area,
            ]
            for field0 in (field, aligned):
                st = field0[selected]
                values.extend(st.mean(0))
                values.extend(np.quantile(st[:, 0], [0.1, 0.25, 0.5, 0.9]))
                values.extend(
                    [
                        field0[:, :, 0][remain].mean(),
                        (field0[:, :, 0][~pixels].sum() / pixels.sum()),
                        (st[:, 0] > 0.6).mean(),
                    ]
                )
            ref = np.median(lab[remain], axis=0)
            sample = lab[selected]
            values.extend(sample.std(0))
            values.extend(abs(np.median(sample, axis=0) - ref))
            values.extend(np.quantile(np.linalg.norm(sample - ref, axis=1), [0.1, 0.5, 0.9]))
            vector = np.array(values, dtype=float)
    return dict(
        code=r["code"],
        kind=r["kind"],
        image=r["image"],
        g=g,
        delta=delta.tolist(),
        gain=gain,
        features=vector,
        shapes=dict(
            before=r["shapes"]["before"],
            registered=source.dump(reg),
            main=source.dump(upper),
            proposal=source.dump(q),
            perimeter=source.dump(full),
        ),
    )


def process(job):
    r, rgb, (field, m) = job
    return features(r, rgb, field, m)


def proposals(model, inputs):
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(inputs), 32):
            block = inputs[i : i + 32]
            rgb = list(pool.map(earlier.image, block))
            pairs = [
                (source.poly(r["shapes"]["before"]), x) for r, x in zip(block, rgb, strict=True)
            ]
            maps = fields(model, pairs)
            yield from pool.map(process, zip(block, rgb, maps, strict=True))


def development(group):
    if group not in {"train", "calibration"}:
        raise ValueError("Development rows only")
    rows = data(group)
    if group == "calibration":
        indices = read(blind.net.SEAL)["groups"][group]["indices"]
    else:
        pool = sorted(set(range(len(rows))) - set(read(blind.REPORT)["indices"]))
        indices = np.random.default_rng(SEED).choice(pool, 1400, replace=False).tolist()
    inputs, targets = [], []
    for j in indices:
        r = rows[j]
        x = r["input"]
        for k, p, y in earlier.variants(r, j, group):
            if k == "upper":
                continue

            def add(tag, q, src=x, truth=y):
                inputs.append(
                    dict(
                        code=src["id"],
                        image=src["image"],
                        g=src["metresPerPixel"],
                        kind=tag,
                        shapes={"before": source.dump(q)},
                    )
                )
                targets.append(truth)

            add(k, p)
            if k == "intact" and not len(p.interiors):
                q = p.convex_hull
                if (q.area - p.area) * x["metresPerPixel"] ** 2 > 2 and q.area < 1.55 * p.area:
                    add("bridge", q)
    return inputs, targets, indices


def train(model):
    reports = {}
    for group in ["train", "calibration"]:
        inputs, targets, indices = development(group)
        print("inputs", group, len(inputs))
        rows = []
        labels = []
        for r, y in zip(proposals(model, inputs), targets, strict=True):
            if r["features"] is None:
                continue
            p, q = [source.poly(r["shapes"][k]) for k in ("before", "proposal")]
            removed = p - q
            bad = (removed & y).area / max(removed.area, 1e-6)
            good = (
                r["kind"] in ("overrun", "bridge")
                and bad < 0.24
                and removed.area * r["g"] ** 2 > 1.0
            )
            rows.append(r)
            labels.append(good)
        y = np.array(labels)
        x = np.stack([r["features"] for r in rows])
        if group == "train":
            classifier = ExtraTreesClassifier(
                n_estimators=160, min_samples_leaf=4, max_depth=13, random_state=SEED, n_jobs=4
            )
            classifier.fit(x, y)
            classifier.n_jobs = 1
        scores = classifier.predict_proba(x)[:, 1]
        # Calibration can veto a change. Choose the lowest cutoff with no wrong patch.
        grid = []
        for i in range(10, 106, 5):
            change = scores >= i / 100
            grid.append(dict(t=i / 100, n=int(change.sum()), bad=int(np.sum(change & ~y))))
        reports[group] = dict(
            indices=indices, inputs=len(inputs), usable=len(rows), good=int(y.sum()), grid=grid
        )
        print(group, len(rows), sum(labels), next(r for r in grid if not r["bad"]))
    cutoff = next(r["t"] for r in reports["calibration"]["grid"] if not r["bad"])
    joblib.dump(classifier, WEIGHTS)
    save(
        FIT,
        dict(
            cutoff=cutoff,
            groups=reports,
            files={
                str(p): digest(p) for p in (Path(__file__), blind.REPORT, earlier.LOCK, WEIGHTS)
            },
        ),
    )


def select(rows, model, cutoff):
    valid = [r for r in rows if r["features"] is not None]
    for r in rows:
        r["score"] = 0.0
    if valid:
        prob = model.predict_proba(np.stack([r["features"] for r in valid]))[:, 1]
        for r, s in zip(valid, prob, strict=True):
            r["score"] = float(s)
    for r in rows:
        r.pop("features")
        shapes = r["shapes"]
        shapes["after"] = shapes["proposal"] if r["score"] >= cutoff else shapes["before"]
        if r["kind"] == "upper":
            r["shapes"] = {k: shapes[k] for k in ("before", "main")}
    return rows


def signature():
    return {
        str(p): digest(p)
        for p in (
            PRED,
            FIT,
            earlier.LOCK,
            Path(__file__),
            Path(earlier.grade.__file__),
            Path(earlier.grade.scoring.__file__),
        )
    }


def main():
    check()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = blind.load()
    if earlier.signature() != read(earlier.LOCK) or earlier.start.signature() != read(
        earlier.start.LOCK
    ):
        raise ValueError("Input drift")
    if LOCK.exists() or PRED.exists():
        raise FileExistsError(LOCK)
    if not FIT.exists():
        train(model)
    trial = read(FIT)
    for path, h in trial["files"].items():
        if digest(Path(path)) != h:
            raise ValueError("Fit drift")
    classifier = joblib.load(WEIGHTS)
    result = {}
    for group, batch in read(earlier.start.PRED).items():
        result[group] = select(list(proposals(model, batch)), classifier, trial["cutoff"])
        print(group, len(batch))
    save(PRED, result)
    save(LOCK, signature())
    print("locked", digest(LOCK))


if __name__ == "__main__":
    main()

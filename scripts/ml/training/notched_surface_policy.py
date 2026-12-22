"""Choose and freeze sparse weight edits and operating points on independent calibration regions."""

import hashlib
from itertools import product

import numpy as np

from .. import roof_notched_surfaces as model
from ..roof_local_terraces import predict_head
from . import fit_notched_surfaces as fit
from . import notched_surface_trial as trial
from .small_eave_returns import read, write


def calibrated_rows():
    rows = fit.collection("calibrate")
    sw = dict(np.load(trial.WORK / "surface.npz"))
    for row in rows:
        with np.load(trial.WORK / "optics/calibrate" / (row["id"] + ".npz")) as z:
            row["optical"] = predict_head(np.r_[z["x"], row["mat"]][None], sw, "surface")[0]
    return rows


def local_calibration(rows):
    fold = dict(np.load(trial.WORK / "line-head.npz"))
    with np.load(trial.WORK / "calibrate-support.npz") as a:
        low = dict(zip(a["ids"], a["p"], strict=True))
    for r in rows:
        r["low"] = low[r["id"]]
        with np.load(trial.WORK / "lines/calibrate" / (r["id"] + ".npz")) as z:
            if z["ok"]:
                r["lineScores"] = predict_head(z["x"], fold, "fold")
                r["lineKeep"] = (z["x"][:, 9] > 0.33) & (z["x"][:, 2] > 0.54)
                r["lineMatch"] = z["match"]
                r["lineProtected"] = z["protected"]
            else:
                r["lineScores"] = np.array([])


def local_plane(rows, s, mode):
    q = np.stack([r["q"] for r in rows])
    o = np.asarray([r["one"] for r in rows], bool)
    counts = np.asarray([r["false"] for r in rows])
    matched_counts = np.asarray([r["matched"] for r in rows])
    tiles = np.array([str(r["tile"]) for r in rows])
    open_rows = np.array([bool(len(r["lineScores"])) for r in rows])
    risk = np.array([r["lineScores"].max() if len(r["lineScores"]) else 1.0 for r in rows])
    low = np.array([r["low"] for r in rows])
    clear = np.array([max(r["panels"]) < 0.5 for r in rows])
    # Closed provisional drawings keep the more conservative v1 behaviour. The extra branch
    # is for open layouts where the old detector has not found even one enclosed main face.
    valid = clear & open_rows & (q[:, 2] <= 0.16) & (q[:, 3] <= 0.38)
    empty = q[:, 4] <= 1 / 17
    valid &= empty if mode == "untraced" else ~empty
    joint = (s[:, 0] + s[:, 1] + 2 * s[:, 2] + 2 * low) / 6
    best = None
    for pc, overall, form, pk in product(
        (0.20, 0.35, 0.45, 0.55, 0.65, 0.75),
        (0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
        (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
        (0.16, 0.24, 0.36, 0.55),
    ):
        keep = valid & (s[:, 2] >= pc) & (joint >= overall) & (low >= form) & (risk <= pk)
        yes = keep & o
        no = keep & ~o
        positives = int(yes.sum())
        errors = int(no.sum())
        regions = len(set(tiles[yes]))
        if positives < 2 or regions < 2 or matched_counts[keep].sum():
            continue
        key = (
            positives - 10 * errors,
            -errors,
            positives,
            regions,
            int(counts[yes].sum()),
            min(overall, pc, form),
            overall,
            form,
            pc,
            -pk,
        )
        if best is None or key > best[0]:
            best = key, [pc, overall, form, pk]
    if best is None or best[0][0] <= 0:
        return dict(cuts=[2, 2, 2, 0], correct=0, wrong=0, gain=0)
    key, policy = best
    return dict(cuts=policy, correct=key[2], wrong=-key[1], gain=key[4])


def line_policy(rows):
    # Even a partially aligned measured line in calibration disqualifies its operating point.
    cuts = []
    for low, high in ((0, 0.4), (0.4, 0.6), (0.6, 1.01)):
        sample = [
            r
            for r in rows
            if len(r["lineScores"]) and max(r["panels"]) < 0.5 and low <= r["low"] < high
        ]
        best = None
        for network, cut, photo, relief in product(
            (0.04, 0.10, 0.16),
            (0.008, 0.012, 0.018, 0.025, 0.035, 0.05, 0.075, 0.10, 0.14, 0.18),
            (0.0, 0.10, 0.20, 0.35, 0.45, 0.55, 0.65),
            (0.0, 0.35, 0.45, 0.55, 0.65),
        ):
            if low == 0 and photo < 0.35:
                continue
            picked = [
                r
                for r in sample
                if r["q"][2] <= network and r["optical"] >= photo and r["low"] >= relief
            ]
            drops = [(r["lineScores"] < cut) & ~r["lineKeep"] for r in picked]
            n = sum(int(m.sum()) for m in drops)
            if not n or any(
                r["lineProtected"][m].any() for r, m in zip(picked, drops, strict=True)
            ):
                continue
            sites = {str(r["tile"]) for r, m in zip(picked, drops, strict=True) if m.any()}
            if len(sites) < 2:
                continue
            key = (n, len(sites), photo, relief, -cut, -network)
            if best is None or key > best[0]:
                best = key, (cut, network, photo, relief)
        cut, net, photo, relief = best[1] if best else (0, 0, 1, 1)
        cuts.append(
            dict(
                low=low,
                high=high,
                cut=cut,
                networkMax=net,
                surfaceMin=photo,
                reliefMin=relief,
                withdrawn=best[0][0] if best else 0,
                possiblyMatchedWithdrawn=0,
            )
        )
    return cuts


def decide():
    rows = calibrated_rows()
    local_calibration(rows)
    base = model.parent.registered()[1]
    original = fit.scores(rows, base)
    outcomes = np.array([r["one"] for r in rows])
    optical = np.array([r["optical"] for r in rows])
    result = []
    for penalty in (0, 4, 20, 80):
        fitted = (
            fit.scores(rows, fit.edited(base, trial.WORK / f"edit-{penalty}.npz"))
            if penalty
            else original
        )
        choices = (("layout",), ("material",), ("material", "layout")) if penalty else ((),)
        for heads in choices:
            scores = original.copy()
            for column, name in enumerate(("material", "layout")):
                if name in heads:
                    scores[:, column] = fitted[:, column]
            error = ((scores - outcomes[:, None]) ** 2).mean(0)
            features = np.column_stack((scores, optical))
            regions = {mode: local_plane(rows, features, mode) for mode in ("untraced", "isolated")}
            result.append(
                dict(
                    edit="parent" if not penalty else f"{penalty}-" + "-".join(heads),
                    penalty=penalty,
                    heads=list(heads),
                    regions=regions,
                    correct=sum(v["correct"] for v in regions.values()),
                    wrong=sum(v["wrong"] for v in regions.values()),
                    correctFalseLines=sum(v["gain"] for v in regions.values()),
                    brier=dict(material=float(error[0]), layout=float(error[1])),
                )
            )
    lines = line_policy(rows)
    write(trial.WORK / "local-policies.json", dict(variants=result, lines=lines))
    return result, lines


def release():
    variants, lines = decide()
    # With equal correct plane decisions and false creases cleared, prefer the better calibrated heads.
    best = max(
        variants,
        key=lambda v: (
            v["correct"] - 10 * v["wrong"],
            -v["wrong"],
            v["correctFalseLines"],
            -sum(v["brier"].values()),
            -len(v["heads"]),
        ),
    )
    if best["edit"] == "parent":
        raise ValueError("Calibration did not qualify a direct weight edit")
    pack = {}
    for f in (f"edit-{best['penalty']}.npz", "surface.npz", "line-head.npz"):
        with np.load(trial.WORK / f, allow_pickle=False) as z:
            pack.update(dict(z))
    for head in ("layout", "material"):
        if head not in best["heads"]:
            for suffix in ("leaves", "delta"):
                key = head + "_" + suffix
                pack[key] = pack[key][:0]
    from io import BytesIO

    out = BytesIO()
    np.savez_compressed(out, **pack)
    body = out.getvalue()
    sha = hashlib.sha256(body).hexdigest()
    dest = model.CARD.with_name(f"{model.VERSION}.{sha[:12]}.npz")
    dest.write_bytes(body)
    corpus = read(trial.WORK / "training-corpus.json")
    card = dict(
        version=model.VERSION,
        weightsSha256=sha,
        parentWeightsSha256=model.parent.registered()[0]["weightsSha256"],
        trainingCorpus=corpus["version"],
        trainSha256=corpus["splits"]["train"]["sha256"],
        calibrationSha256=corpus["splits"]["calibration"]["sha256"],
        ambiguousNativeFoldRequiresRepeat=True,
        repeatedSurfaceMin=0.5,
        multiPlaneVeto=0.5,
        editPenalty=best["penalty"],
        editedHeads=best["heads"],
        calibrationBrier=best["brier"],
        editLimit=0.12,
        changedLeaves={k: len(pack[k + "_leaves"]) for k in ("layout", "material")},
        calibrationRoofs=corpus["splits"]["calibration"]["roofs"],
        variants=variants,
        planes=best["regions"],
        linePolicy=lines,
    )
    write(model.CARD, card)
    print("release", sha, card["changedLeaves"], flush=True)
    return card


if __name__ == "__main__":
    import os

    release()
    os._exit(0)

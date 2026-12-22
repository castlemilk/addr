"""Calibrate the expected length supported by a survey, including partially correct valley lines."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_gable_length as model
from ..scene_training import atomic_json
from . import fit_simple_valleys as fitting
from . import gable_length_roster as roster
from .train_fold_retrace import save_arrays
from .train_valley_branches import export


def prepare(rows, site):
    end = np.cumsum(rows["count"])
    start = np.r_[0, end[:-1]]
    # A partially correct valley contributes its aligned ground length even when the survey
    # divides that crease into spans which cannot obtain a whole-line match.
    y = np.array([rows["y"][a:b].mean() for a, b in zip(start, end, strict=True)])
    native, fused = model.describe(
        rows["x"],
        rows["rise"],
        rows["count"],
        rows["length"],
        site["native_site"],
        site["measured_site"],
    )
    return y, native, fused


def fit():
    base, site = model.shape.registered()
    groups = {
        k: fitting.load_samples(
            [j for j in fitting.dev.batches() if (j[0] == "calibration") == val]
        )
        for k, val in (("train", False), ("validation", True))
    }
    data = {k: prepare(s, site) for k, s in groups.items()}
    tr, va = groups["train"], groups["validation"]
    target = data["validation"][0] * va["length"]
    policy, weights, stats = {}, {}, {}
    for index, name in enumerate(("native", "measured"), 1):
        head = HistGradientBoostingRegressor(
            max_iter=95,
            max_leaf_nodes=13,
            min_samples_leaf=26,
            learning_rate=0.07,
            l2_regularization=4,
            early_stopping=False,
            random_state=431,
        )
        with threadpool_limits(1):
            head.fit(
                data["train"][index],
                data["train"][0],
                sample_weight=np.where(tr["kind"] > 0, 2.5, 1),
            )
            prediction = np.clip(head.predict(data["validation"][index]), 0, 1) * va["length"]
        weights.update({name + "_" + k: v for k, v in export(head).items()})

        def floor(mask, retain, predicted=prediction):
            # Withhold the largest possible set while keeping all substantial matches and
            # the specified fraction of partially measured length on calibration buildings.
            elig = mask & (target > 0.02)
            if not elig.any():
                return 0.0
            candidates = np.unique(np.r_[0, predicted[elig]])
            return (
                float(
                    max(
                        t
                        for t in candidates
                        if not np.any(va["whole"] & mask & (predicted < t))
                        and target[mask & (predicted < t)].sum()
                        <= (1 - retain) * target[mask].sum() + 1e-9
                    )
                )
                * 0.84
            )

        current = va["kind"] == 2
        native_prior = model.tree_scores(data["validation"][1], site["native_line"])
        past_failed = current & (native_prior < base["native"]["incumbent"])
        if name == "measured":
            height_prior = model.tree_scores(
                data["validation"][2][:, data["validation"][1].shape[1] :], site["measured_line"]
            )
            past_failed |= current & (height_prior < base["measured"]["incumbent"])
        # Explicitly budget at most 1% of marked calibration length on uncertain old branches.
        incumbent = floor(past_failed, 0.99)
        # A restored arm can be rejected if all observed examples above a quarter metre survive.
        new = va["kind"] == 1
        new_veto = floor(new, 0.985)
        # Restoring a previously withdrawn, newly introduced line requires a larger expected
        # length and independent support from the complete-branch verifier.
        new_restore = (
            max(0.65, float(np.quantile(prediction[new & ~va["whole"]], 0.8)))
            if np.any(new & ~va["whole"])
            else 2.0
        )
        marks = va["whole"] & (va["kind"] == 2)
        strong = float(max(1.5, np.median(prediction[marks]))) if marks.any() else 4.0
        policy[name] = dict(
            incumbent=incumbent, newVeto=new_veto, newRestore=new_restore, strong=strong
        )
        kept = past_failed & (prediction >= incumbent)
        stats[name] = dict(
            uncertainEstablished=int(past_failed.sum()),
            supportedM=round(float(target[past_failed].sum()), 3),
            preservedM=round(float(target[kept].sum()), 3),
            retained=int(kept.sum()),
            lineMAE=round(float(np.abs(prediction - target).mean()), 3),
        )
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(model.CARD, dict(version=model.VERSION, sha256=model.identity(), policy=policy))
    earlier = json.loads((roster.earlier.OUT / "training.json").read_bytes())
    atomic_json(
        roster.OUT / "training.json",
        dict(
            trainingIds=earlier["trainingIds"],
            validationIds=earlier["validationIds"],
            reference=fitting.digest(roster.earlier.OUT / "training.json"),
            code=fitting.digest(__file__),
            policy=policy,
            calibration=stats,
        ),
    )
    print(policy, stats, flush=True)


if __name__ == "__main__":
    fit()

"""Fit supplemental span verification on realistic development outlines and freeze operating points."""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import pitch_junction_evidence as evidence
from .. import pitch_junction_spans as spans
from .. import roof_line_field as field
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import bench_pitch_junctions as trial
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from .fit_roof_line_selector import targets
from .pitch_junction_data import OUT, WORK
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table


@lru_cache(maxsize=2)
def answers(group):
    return read(aerial.WORK / group / "answers.json")


def observe(job):
    group, r = job
    cv2.setNumThreads(1)
    uid = r["id"]
    folder = aerial.WORK / group
    graph = folder / "graphs" / (uid + ".json")
    core = read(bench.WORK / "before" / group / (uid + ".json"))
    assert core["eave"] == digest(graph) and core["photo"] == r["photo"]
    im, views = aerial.photographs(folder, r)
    roof = shell(read(graph))
    learning = group in ("fit", "rankfit")
    if learning:
        wide = field.additions(im, roof, r["g"], core["lines"])
        pool = spans.pool(*trial.trial(), im, roof, r["g"])
    else:
        all_lines = trial.wider(group)[uid]["lines"]
        n = len(core["lines"])
        assert all_lines[:n] == core["lines"]
        wide = all_lines[n:]
        path = WORK / "candidates" / group / (uid + ".json")
        pool = read(path)
        if group == "calibrate":
            assert digest(path) == read(OUT / "calibration-pools.json")[uid]
        else:
            frozen = pools(group)
            assert digest(path) == frozen[uid]["pool"]
    rows, x = evidence.evidence(im, views, roof, r["g"], core["lines"], wide, pool)
    dest = WORK / "evidence" / group / (uid + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if learning:
        ref = bench.truth(r, answers(group)[uid])
        xy = np.array([q["points"] for q in rows]).reshape(-1, 2, 2) * r["g"]
        y = np.stack([targets(xy, ref[k]) for k in spans.ROLES], axis=1)
        np.savez_compressed(dest, x=x, y=y)
        return uid, len(x)
    f = WORK / "evidence.npz"
    ranked = evidence.scored(
        rows, x, field.segment_heads(f, read(OUT / "verification-training.json")["weights"])
    )
    return uid, dict(
        core=core["lines"], wide=wide, ranked=ranked, eave=core["eave"], photo=r["photo"]
    )


@lru_cache(maxsize=8)
def pools(group):
    file = WORK / (group + "-after.json")
    assert digest(file) == read(OUT / (group + "-predictions.json"))["predictions"]
    return read(file)


def train():
    jobs = bench.jobs(["fit", "rankfit"])
    assert len({r["id"] for _, r in jobs}) == len(jobs)
    bench.parallel(observe, jobs)
    xs, ys, ws = [], [], []
    for group, r in jobs:
        with np.load(WORK / "evidence" / group / (r["id"] + ".npz")) as f:
            if len(f["x"]):
                xs.append(f["x"])
                ys.append(f["y"])
                ws.extend([1 / np.sqrt(len(f["y"]))] * len(f["y"]))
    x, y, w = map(np.asarray, (np.concatenate(xs), np.concatenate(ys), ws))
    packed = {}
    for i, k in enumerate(spans.ROLES):
        s = w.copy()
        for c in (True, False):
            s[y[:, i] == c] *= len(y) / (2 * s[y[:, i] == c].sum())
        tree = HistGradientBoostingClassifier(
            random_state=6819,
            max_iter=170,
            max_depth=4,
            max_leaf_nodes=16,
            min_samples_leaf=55,
            l2_regularization=6,
            learning_rate=0.06,
            early_stopping=False,
        )
        tree.fit(x, y[:, i], sample_weight=s)
        packed.update({k + "_" + name: v for name, v in table(tree, x, 4).items()})
    file = WORK / "evidence.npz"
    np.savez_compressed(file, **packed)
    write(
        OUT / "verification-training.json",
        dict(
            roofs=len(jobs),
            paired=sum(bool(r["pair"]["accepted"]) for _, r in jobs),
            observations=len(x),
            positives=y.sum(0).tolist(),
            weights=digest(file),
        ),
    )


def calibration():
    group = "calibrate"
    cases = dict(bench.parallel(observe, bench.jobs([group])))
    write(WORK / "calibrate-evidence.json", cases)
    keeps = [0, 0.22, 0.38, 0.52, 0.65, 0.76, 0.86, 0.92, 0.96, 1.000001]
    adds = [0.55, 0.70, 0.79, 0.85, 0.89, 0.92, 0.945, 0.965, 0.98, 0.99, 0.995, 1.000001]
    selected = {}
    details = {}
    for k in spans.ROLES:
        old = np.zeros(2, int)
        changes = np.zeros((len(keeps), len(adds), 4), int)
        # Per-role grid. Verify the chosen joint drawing again in the held-out comparisons.
        for _, row in bench.jobs([group]):
            uid, g = row["id"], row["g"]
            c = cases[uid]
            truth = bench.truth(row, answers(group)[uid])[k]
            core, wide = c["core"], c["wide"]

            def score(lines, role=k, scale=g, refs=truth):
                proposals = trial.metric_lines(lines, role, scale)
                matches = dict(line_match_pairs(refs, proposals))
                return set(matches), len(proposals) - len(matches)

            hits, fp = score(core + wide)
            old += [len(hits), fp]
            valid = [q for q in c["ranked"] if q["kind"] == k]
            options = sorted((q for q in valid if "incumbent" not in q), key=lambda q: -q["score"])
            for i, threshold in enumerate(keeps):
                ix = {q["incumbent"] for q in valid if "incumbent" in q and q["score"] >= threshold}
                kept = core + [q for j, q in enumerate(wide) if q["kind"] != k or j in ix]
                order = field.select(options, {k: adds[0]}, g, prior=kept)
                for j, level in enumerate(adds):
                    found, false = score(kept + [q for q in order if q["score"] >= level])
                    changes[i, j] += [
                        len(found) - len(hits),
                        false - fp,
                        len(found - hits),
                        len(hits - found),
                    ]
        delta, false, recovered, lost = changes.transpose(2, 0, 1)
        # Prefer simultaneous recall and precision gains. At parity keep the incumbent geometry.
        ok = (delta >= 0) & (false <= 0)
        merit = np.where(ok, delta - 0.40 * false - 0.25 * lost, -1e4)
        best = np.unravel_index(merit.argmax(), merit.shape)
        # In a tie keep more prior strokes and use the stricter addition threshold.
        best = min(zip(*np.where(merit == merit[best]), strict=True), key=lambda p: (p[0], -p[1]))
        selected[k] = dict(keep=keeps[best[0]], add=adds[best[1]])
        details[k] = dict(
            baseline=old.tolist(), delta=changes[best].tolist(), grid=changes.tolist()
        )
    import shutil

    shutil.copyfile(WORK / "evidence.npz", evidence.CARD.with_suffix(".npz"))
    write(
        OUT / "verification-calibration.json",
        dict(roofs=len(cases), keeps=keeps, adds=adds, counts=details, policy=selected),
    )
    write(
        evidence.CARD,
        dict(
            version=evidence.VERSION,
            generator=digest(spans.CARD),
            engine=digest(Path(evidence.__file__)),
            selector=digest(WORK / "evidence.npz"),
            training=digest(OUT / "verification-training.json"),
            calibration=digest(OUT / "verification-calibration.json"),
            policy=selected,
            reviewFloor=0.70,
            reviewLimit=2,
        ),
    )
    print(selected, {k: d["delta"] for k, d in details.items()}, flush=True)


def draw():
    from .fit_wing_valley_spans import sample

    card = evidence.settings()[1]
    for group in [*bench.FRESH, *trial.fresh()]:
        jobs = bench.jobs([group])
        cases = dict(bench.parallel(observe, jobs))
        branches = dict(bench.parallel(sample, jobs))
        rows = {}
        for _, r in jobs:
            c = cases[r["id"]]
            core, wide, ranked = c["core"], c["wide"], c["ranked"]
            branch = branches[r["id"]]
            folder = aerial.WORK / group
            im, views = aerial.photographs(folder, r)
            roof = shell(read(folder / "graphs" / (r["id"] + ".json")))
            lines, suggestions = evidence.drawing(
                im,
                views,
                roof,
                r["g"],
                core,
                wide,
                ranked,
                branch,
                trial.trial()[0],
                card,
                review=True,
            )
            pool = [q for q in ranked if "incumbent" not in q] + branch
            file = WORK / "verified-candidates" / group / (r["id"] + ".json")
            write(file, pool)
            rows[r["id"]] = dict(
                lines=lines, review=suggestions, pool=digest(file), photo=c["photo"], eave=c["eave"]
            )
        path = WORK / (group + "-verified.json")
        write(path, rows)
        write(
            OUT / (group + "-verified-seal.json"),
            dict(
                model=digest(evidence.CARD),
                predictions=digest(path),
                inputs=digest(aerial.WORK / group / "inputs.json"),
            ),
        )
        print(group, len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train", "calibrate", "draw"))
    {"train": train, "calibrate": calibration, "draw": draw}[cli.parse_args().stage]()

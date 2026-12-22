"""Extract possible sections on the frozen cohort without opening local edits."""

from pathlib import Path

import cv2
import numpy as np
from shapely.affinity import translate

from ..roof_attached_sections import observe
from .mooroolbark_vicmap_corpus import Archive
from .predict_shadow_eaves import read
from .replay_eave_continuity import last
from .train_attached_sections import PREVIOUS, SOURCE, WORK, digest, write


def verify_frame(old, wide, pad):
    if not np.array_equal(old, wide[pad : pad + len(old), pad : pad + old.shape[1]]):
        raise ValueError("Changed source pixels in wider frame")


def wide_frame(key, src, old, archive, cache):
    original = src["frame"]
    for pad in (256, 128, 64):
        bounds = (np.asarray(original["bounds"]) + np.array([-1, -1, 1, 1]) * pad).tolist()
        frame = dict(id=key, bounds=bounds)
        path = WORK / "chips" / (key + ".png")
        prior = cache.get(key, {})
        if prior.get("bounds") == bounds and path.exists() and digest(path) == prior["chipSha256"]:
            frame = prior
        elif not archive.chip(frame, workspace=WORK):
            continue
        wide = cv2.imread(str(path))[:, :, ::-1].copy()
        verify_frame(old, wide, pad)
        cache[key] = frame
        return wide, pad
    return old, 0


def bindings():
    return {
        k: digest(d / "predictions.json")
        for k, d in zip(
            ("base", "outlines", "inputs"),
            (PREVIOUS, last.base.ASSOCIATION, last.base.PREV),
            strict=True,
        )
    }


def collect():
    cv2.setNumThreads(1)
    base = last.base
    denied = base.splits()
    files = bindings()
    before = read(PREVIOUS / "predictions.json")
    source = read(base.PREV / "predictions.json")["rows"]
    inputs = read(base.ASSOCIATION / "predictions.json")
    if (
        len(source) != before["rows"]
        or source.keys() != inputs["rows"].keys()
        or inputs["source"] != files["inputs"]
        or set(source) & denied
        or before["model"] != digest(PREVIOUS / "model.json")
    ):
        raise ValueError("Changed baseline or local input split")
    WORK.mkdir(parents=True, exist_ok=True)
    cache_file = WORK / "frames.json"
    cache = read(cache_file) if cache_file.exists() else {}
    archive = Archive()
    results = {}
    features = []
    try:
        for key, row in inputs["rows"].items():
            src = source[key]
            frame = src["frame"]
            photo = base.PREV / frame["src"]
            if (
                digest(photo) != row["source"]
                or row["origin"] != frame["offset"]
                or frame["chipSha256"] != row["source"]
            ):
                raise ValueError("Changed local input chip")
            if row["parts"] or key in before["changes"] or row["footprint"]["holes"]:
                results[key] = dict(skip="existing component, prior change or hole")
                continue
            old = cv2.imread(str(photo))[:, :, ::-1].copy()
            g = src["g"]
            roof = translate(base.polygon(row["footprint"]), *row["origin"])
            # The old 120px margin is narrower than the possible section.
            # Give all eligible roofs the same chance of seeing its far side.
            rgb, pad = wide_frame(key, src, old, archive, cache)
            cs, x = observe(translate(roof, pad, pad), rgb, g)
            if len(results) % 10 == 0:
                write(cache_file, cache)
            poses = []
            if cs:
                features.append(x)
                for c in cs:
                    poses.append(
                        dict(
                            edge=c.edge,
                            ring=(c.ring - pad - row["origin"]).tolist(),
                            support=c.support,
                            depth=c.depth,
                            contact=c.contact,
                        )
                    )
                print(key, "choices", len(cs), "wider pad", pad)
            results[key] = dict(
                source=row["source"],
                offset=row["origin"],
                pad=pad,
                choices=poses,
                photo=cache[key]["chipSha256"] if pad else row["source"],
            )
    finally:
        archive.workers.shutdown()
        write(cache_file, cache)
    if files != bindings():
        raise ValueError("Sources changed mid-run")
    file = WORK / "local.npy"
    np.save(file, np.vstack(features) if features else np.empty((0, 0)))
    write(
        WORK / "local.json",
        dict(
            inputs=files,
            source=digest(SOURCE),
            collector=digest(Path(__file__)),
            data=digest(file),
            rows=results,
        ),
    )
    print(
        "eligible",
        sum("choices" in r for r in results.values()),
        "roofs with candidates",
        sum(bool(r.get("choices")) for r in results.values()),
    )


if __name__ == "__main__":
    collect()

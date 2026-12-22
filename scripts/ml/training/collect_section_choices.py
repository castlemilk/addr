"""Run frozen competitors on all proposals before joining test references."""

from pathlib import Path

import cv2
import numpy as np

from .. import roof_lower_sections as roof
from .. import roof_section_rank as net
from ..roof_level_support import segments
from .calibrate_lower_sections import engine, weights
from .predict_shadow_eaves import write
from .replay_lower_sections import local_images
from .section_rank_data import CACHE, OUT, PREV, TESTS, bank, digest, read, tables
from .select_patch_support import infer


def models():
    info = read(OUT / "rank.json")
    if info["code"] != digest(Path(net.__file__)):
        raise ValueError("Stale network")
    ck = []
    for fname, h in info["weights"].items():
        if digest(OUT / fname) != h:
            raise ValueError("Changed weights")
        with np.load(OUT / fname) as pack:
            ck.append(dict(pack))
    return weights(), ck


def responses(x, model):
    m, ck = model
    raw = engine.combine([infer(x, m["trees"][k]) for k in engine.HEADS])
    z = np.stack([net.predict(x, head) for head in ck])
    return np.column_stack(
        (
            raw["conservative"],
            raw["joint"],
            z.mean(0),
            z.std(0),
            x[:, [9, 17, 21, 8, 13, 14, 10, 22]],
        )
    )


def locality():
    rows = []
    xs = []
    for uid, _, p, off, rgb, g, peers in local_images():
        lines = segments(rgb, g)
        cs = roof.offers(p, rgb, g, lines)
        if cs:
            xs.append(roof.features(rgb, g, cs, lines))
        rows.append(
            dict(
                key=uid,
                uid=uid,
                count=len(cs),
                edges=[i for i, q, _ in cs],
                q=[q.tolist() for i, q, _ in cs],
                p=p.wkt,
                off=off.tolist(),
                g=g,
                peers=[v.wkt for v in peers],
            )
        )
    write(CACHE / "local.json", rows)
    return np.vstack(xs)


def collect():
    CACHE.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    model = models()
    if read(OUT / "rank.json")["splits"] != bank.split_check():
        raise ValueError("Changed split")
    meta = {}
    for group in ("calibration", "wide-calibration", "local", *TESTS, "wide"):
        x = locality() if group == "local" else np.vstack([a for _, _, a, _, _ in tables(group)])
        result = responses(x, model)
        path = CACHE / (group + "-responses.npy")
        np.save(path, result)
        meta[group] = digest(path)
        print(group, result.shape)
        del x
    write(
        CACHE / "responses.json",
        dict(
            scores=meta,
            local=digest(CACHE / "local.json"),
            model=digest(OUT / "rank.json"),
            previous=digest(PREV / "model.json"),
            code=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    collect()

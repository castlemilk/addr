"""Run archived validation controls and controlled perturbations on separate Swiss sheets."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt
from shapely.affinity import translate

from .. import roof_eave_routing as engine
from . import collect_eave_alternatives as bank
from .reserve_eave_routing import OUT, digest, old, read, save, verify


def trial(p, rgb, g, near, z, pack, trained, registration=None, *, compare=True):
    raw = old.current(p, rgb, g, z, near, pack)
    modes, _ = old.options(p, rgb, g, near, raw, trained)
    methods = {k: modes[k] for k in ("parent", "review", "chosen")}
    if compare:
        methods["compact"] = engine.route(
            p, rgb, g, near, prior=modes["review"], registration_px=registration, wide=False
        )
    methods["route"] = engine.route(
        p, rgb, g, near, prior=modes["review"], registration_px=registration
    )
    return {
        k: {
            x: y
            for x, y in a.items()
            if x
            in (
                "status",
                "proposal",
                "reason",
                "shift",
                "votes",
                "blockedM2",
                "move",
                "edge",
                "alternative",
            )
        }
        for k, a in methods.items()
    }


def stress(target, g, shape, seed):
    yield "clean", target
    angle = (seed % 16) * np.pi / 8
    offset = 4 * np.array([np.cos(angle), np.sin(angle)])
    p = translate(target, *(offset / g))
    if engine.eaves.frame(p, g, shape) is not None:
        yield "large", p
    frame = engine.eaves.frame(target, g, shape)
    yield "side", engine.eaves.slide(frame, g, seed % 4, 0.4 if (seed // 4) % 2 else -0.4)


def test_sheet(job, pack, trained, labels):
    _, tile, *_ = job
    lookup = {r["uid"]: r["sha"] for r in labels if r["tile"] == tile}
    if not lookup:
        return
    rows, origins, folder = bank.locate(job)
    surface = bank.base.audit.frozen.data.raster(job[-1])
    for row in rows:
        k = row["uid"]
        if k not in lookup:
            continue
        sha = lookup.pop(k)
        seed = int(sha[:8], 16)
        rgb = bank.base.photo(folder / (k + ".png"), sha)
        p = from_wkt(row["p"])
        z = bank.base.wall.grid(rgb, bank.G, surface, np.asarray(origins[k]) * bank.G, 0.5)
        for kind, test in stress(p, bank.G, rgb.shape, seed):
            methods = trial(test, rgb, bank.G, [], z if seed % 3 else None, pack, trained)
            stats = {}
            for name, a in methods.items():
                q = Polygon(a["proposal"]) if a["proposal"] else test
                stats[name] = round(q.hausdorff_distance(p) * bank.G, 4)
            yield dict(
                uid=k,
                tile=tile,
                sha=sha,
                kind=kind,
                errors=stats,
                reason=methods["route"]["reason"],
            )
    if lookup:
        raise ValueError("Missing validation images")


def main():
    cv2.setNumThreads(1)
    verify()
    pack = old.base.weights()
    trained = old.training.load()
    labels = read(old.parent.FIRST / "fit.json")["validation"]
    rows = []
    for job in bank.jobs("validation"):
        rows.extend(test_sheet(job, pack, trained, labels))
    if len([r for r in rows if r["kind"] == "clean"]) != len(labels):
        raise ValueError("Incomplete controls")
    summary = {}
    for kind in ("clean", "large", "side"):
        selected = [r for r in rows if r["kind"] == kind]
        count = {
            name: sum(v["errors"][name] <= 0.35 for v in selected) for name in rows[0]["errors"]
        }
        veto = [
            r["uid"] for r in selected if r["errors"]["review"] <= 0.35 < r["errors"]["route"]
        ]
        summary[kind] = dict(n=len(selected), within=count, lost=veto)
        print(
            kind,
            len(selected),
            count,
            "lost",
            len(veto),
            Counter(r["reason"] for r in selected if r["uid"] in veto),
        )
    cache = dict(
        engine=digest(Path(engine.__file__)),
        driver=digest(Path(__file__)),
        rows=rows,
        summary=summary,
    )
    save(OUT / ("validation-" + cache["engine"][:12] + ".json"), cache)


if __name__ == "__main__":
    main()

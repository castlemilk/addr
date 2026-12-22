"""Generate candidates from input outlines and native RGB only. Blocks stay in one coordinate frame."""

from collections import defaultdict

import cv2
from shapely import Polygon
from shapely.affinity import translate

from . import challenge_run_offsets as challenge
from . import samples_run_offsets as sample
from . import select_run_offsets as selection
from . import train_run_offsets as fit
from .reserve_run_offsets import CACHE, PRIOR, SPLIT, WORK, digest, read, seal, verify

OFFERS = WORK / "offers.json"


def safety(p, q, g, neighbours):
    if not q.is_valid or q.is_empty or len(p.interiors) != len(q.interiors):
        return "opening"
    if p.interiors:
        if any(
            not Polygon(a).equals(Polygon(b)) for a, b in zip(p.interiors, q.interiors, strict=True)
        ):
            return "opening"
    added = q - p
    if not added.is_empty and any(added.distance(other) * g < 0.2 for other in neighbours):
        return "neighbour"
    return ""


def main():
    verify()
    cv2.setNumThreads(1)
    inputs = read(challenge.INPUTS)
    for path, h in inputs["files"].items():
        if digest(path) != h:
            raise ValueError(path)
    model = fit.load()
    selector, _ = selection.load()
    sources = read(PRIOR / "split.json")["rows"] | read(SPLIT)["archive"]
    records = inputs["rows"]
    groups = defaultdict(list)
    for key, v in records.items():
        k = v["source"]
        if sources[k]["role"] in ("train", "calibration"):
            raise ValueError(k)
        groups[k].append(key)
    peers = read(CACHE / "predictions.json")["archive"]
    rows = {}
    for k, keys in groups.items():
        source = sources[k]
        data = fit.photo(source)
        g = source["g"]
        neighbours = peers.get(k, {}).get("peers", [])
        world = [translate(Polygon(*records[j]["start"]), dx, dy) for j, dx, dy in neighbours]
        for key in keys:
            start = records[key]["start"]
            p = Polygon(*start)
            choices, skip = sample.propose(model, data, p, g)
            for o in choices:
                o["block"] = safety(p, Polygon(*o["shape"]), g, world)
            rows[key] = dict(
                start=start, source=k, g=g, peers=neighbours, choices=choices, skip=skip
            )
        if len(rows) % 50 == 0:
            print(len(rows))
    selection.rank(list(rows.values()), selector)
    seal(
        OFFERS,
        dict(
            rows=rows,
            files={
                str(f): digest(f)
                for f in (
                    selection.RULES,
                    fit.META,
                    CACHE / "predictions.json",
                    challenge.INPUTS,
                    fit.lines.__file__,
                    sample.__file__,
                    __file__,
                )
            },
        ),
    )
    print(len(rows), sum(len(z["choices"]) for z in rows.values()))


if __name__ == "__main__":
    main()

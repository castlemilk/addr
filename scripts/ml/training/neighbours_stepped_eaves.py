"""Post-lock audit. Replay the existing peer veto with other mapped buildings only."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon, from_wkb

from . import lower_section_neighbours as maps
from . import replicate_stepped_eaves as run
from .train_stepped_eaves import OUT, bank, digest, model, read, save


def inputs():
    if run.signature() != read(run.LOCK):
        raise ValueError("Stale predictions")
    sets = {group: bank.roster(group) for group in [*run.run.TEST, "repeat"]}
    batches = defaultdict(dict)
    info = {}
    for a in read(run.OUTPUT):
        if "site" not in a or not a["proposal"]:
            continue
        photo = sets[a["site"]][a["index"]][1]["input"]
        file = Path(photo["image"]["path"])
        uid = photo["id"]
        meta = read(file.parent / "completed.json")
        path = Path(meta["folder"]) / (photo["tile"] + ".roofs.json")
        if digest(path) != meta["partition"] or a["image"] != digest(file):
            raise ValueError("Survey mismatch")
        # Pixel registration only. The target mesh is excluded by ID inside
        # mapped(), before any nearby rings are returned to permit().
        origin = read(file.parent / "answers.json")[uid]["pixelOrigin"]
        with Image.open(file) as im:
            batches[path][uid] = (np.array(origin), np.array(im.size), a["g"])
        info[a["code"]] = (uid, a)
    peers = {}
    refs = {}
    for path, records in batches.items():
        values, sha = maps.mapped(path, records)
        if peers.keys() & values.keys():
            raise ValueError("Repeated roof id")
        peers.update(values)
        refs[str(path)] = sha
    results = {}
    for code, (uid, row) in info.items():
        p = Polygon(row["before"])
        q = Polygon(row["proposal"])
        add = q.difference(p)
        others = {k: from_wkb(blob) for k, blob in peers[uid]}
        if uid in others:
            raise ValueError("Self in peers")
        g = row["g"]
        if any(not n.is_valid or n.is_empty for n in others.values()):
            raise ValueError("Bad map geometry")
        yes = model.permit(p, q, g, list(others.values()))
        conflict = {
            k: round(add.intersection(peer).area * g * g, 4)
            for k, peer in others.items()
            if add.distance(peer) * g < 0.25
        }
        if yes == bool(conflict):
            raise ValueError("Unexpected veto")
        results[code] = dict(
            uid=uid, allowed=yes, conflicts=conflict, peers=len(others), beforeMap=row["accepted"]
        )
    return dict(
        parent=digest(run.LOCK),
        implementation=digest(Path(maps.__file__)),
        maps=refs,
        results=results,
    )


def main():
    data = inputs()
    save(OUT / "other-buildings.json", data)
    for code, row in data["results"].items():
        if row["beforeMap"] and not row["allowed"]:
            print(code, row["conflicts"])
    print("Checked", len(data["results"]), "drawings")


if __name__ == "__main__":
    main()

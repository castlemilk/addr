"""Group Vicmap properties by overlapping image and reserve unseen contiguous areas before annotation."""

import math
from pathlib import Path

from PIL import Image

from . import audit_connected_eaves as prior
from . import mooroolbark_vicmap_corpus as vic
from .reserve_connected_eaves import WORK as BEF
from .reserve_connected_eaves import digest, read, save

OUT = Path("docs/roof-model-loops/local-returns")
WORK = Path(".run/roof-model-loop/local-returns")
RED = Path("docs/mooroolbark-residential/roof-redraw")
SPLIT = OUT / "split.json"
SEED = 161758
BASE = "6bf846cd61c53ba086593d5d1e37d3a2fc90afc2188f30d5917e5092d7d51f27"
__all__ = ["read", "save", "digest", "OUT", "WORK", "BEF", "SEED", "SPLIT", "RED", "check"]


def check_parent():
    if digest(prior.DECISION) != BASE:
        raise ValueError("Previous decision drift")
    for f, h in read(prior.DECISION)["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)


def expected():
    check_parent()
    frames = read(prior.live.source.REG)
    blocked = set()
    priorhash = set()
    sources = set()
    for r in read(BEF / "outputs.json")["local"]:
        key = r["code"]
        x, y = frames[key]["origin"]
        with Image.open(r["photo"]["path"]) as im:
            w, h = im.size
        blocked.update(vic.tile_keys([x, y, x + w, y + h]))
        priorhash.add(r["photo"]["sha256"])
        sources.add(frames[key]["source"])
    rows = read(RED / "current.json")["cases"]
    roster = {r["id"]: r for r in read(RED / "roster.json")["cases"]}
    all_tiles = blocked.copy()
    for r in rows:
        all_tiles.update(tuple(t[:2]) for t in r.get("context", r)["tiles"])
    for r in vic.records(vic.REPORT / "corpus.jsonl"):
        all_tiles.update(tuple(t[:2]) for t in r["tiles"])
    for r in rows:
        if not r["eligiblePool"]:
            blocked.update(tuple(t[:2]) for t in r.get("context", r)["tiles"])
    selection = {}
    for r in rows:
        if r["experimentRole"] != "fit":
            continue
        c = r["context"]
        if (
            r["frame"] in sources
            or c["chipSha256"] in priorhash
            or r.get("referenceSeen")
            or set(vic.tile_keys(c["bounds"])) & blocked
        ):
            raise ValueError(r["id"])
        if r["split"] != "train" or r["store"] != "corpus":
            raise ValueError(r["id"])
        f = Path(".run/roof-redraw/chips") / (str(r["n"]) + ".png")
        if digest(f) != c["chipSha256"]:
            raise ValueError(f)
        w = roster[r["id"]]["window"].copy()
        w[:2] = [w[k] + r["bounds"][k] - c["bounds"][k] for k in range(2)]
        selection[str(r["n"])] = dict(
            role="train",
            photo=str(f),
            sha=c["chipSha256"],
            bounds=c["bounds"],
            tiles=c["tiles"],
            g=r["g"],
            key=r["id"],
            window=w,
            frame=r["frame"],
            revision=r["revision"],
        )
    if len(selection) != 20:
        raise ValueError(len(selection))
    avoid = {(x + i, y + j) for x, y in all_tiles for i in range(-1, 2) for j in range(-1, 2)}
    import numpy as np

    rng = np.random.default_rng(SEED)
    cells = [(x, y) for x in range(947530, 947600) for y in range(643258, 643348)]
    for j in range(15):
        for i in rng.permutation(len(cells)):
            x, y = cells[i]
            area = [256 * x, 256 * y, 256 * (x + 3), 256 * (y + 3)]
            keys = vic.tile_keys(area)
            if not set(keys) & avoid:
                break
        else:
            raise ValueError("No unshared tile")
        avoid.update((x + i, y + k) for i in range(-4, 7) for k in range(-4, 7))
        letter = chr(65 + j)
        role = "train" if j < 8 else "calibration" if j < 12 else "check"
        lat = math.degrees(math.atan(math.sinh(math.pi * (1 - (y + 1.5) / 2**19))))
        selection[letter] = dict(
            role=role,
            bounds=area,
            g=vic.zoom_mpp(lat, 20),
            revision=1,
            key=letter,
            photo=str(WORK / "chips" / (letter + ".png")),
        )
    return dict(
        reserved=len(blocked),
        archive=len(all_tiles),
        rows=selection,
        files={
            str(p): digest(p)
            for p in [
                Path(__file__),
                prior.DECISION,
                RED / "current.json",
                RED / "roster.json",
                prior.live.source.REG,
                vic.REPORT / "corpus.jsonl",
            ]
        },
    )


def check():
    info = read(SPLIT)
    raw = expected()
    used = {}
    for k, r in info["rows"].items():
        if digest(Path(r["photo"])) != r["sha"]:
            raise ValueError(k)
        role = r["role"]
        for x, y, h in r["tiles"]:
            for unique in [(x, y), h]:
                if used.setdefault(unique, role) != role:
                    raise ValueError("Image across splits")
        if k.isalpha():
            r.pop("tiles")
            r.pop("sha")
    if raw != info:
        raise ValueError("Split drift")


def main():
    raw = expected()
    print("archive", raw["archive"])
    api = vic.Archive()
    for key, r in raw["rows"].items():
        if key.isalpha():
            if not api.chip(dictrow := {"id": key, "bounds": r["bounds"]}, workspace=WORK):
                raise ValueError(key)
            r.update(sha=dictrow["chipSha256"], tiles=dictrow["tiles"])
            print(key, r["role"])
    save(SPLIT, raw)
    check()


if __name__ == "__main__":
    main()

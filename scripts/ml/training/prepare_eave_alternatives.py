"""Reserve unfamiliar roofs using only the two earlier assessors. Never open review marks."""

from pathlib import Path
from unittest.mock import patch

from . import confirm_eave_evidence as parent
from . import reserve_eave_evidence as reserve
from .reserve_eave_evidence import digest, read, save

OUT = Path("docs/roof-model-loops/eave-alternatives")
CACHE = Path(".run/roof-model-loop/eave-alternatives")
TOWNS = ("Duebendorf", "Gossau", "Langenthal", "Locarno")
OLD = "054517d11acf5616947e16aa698ef4d39ea5a083312c374318990fc44224cc89"
base = parent.base


def verify_parent():
    base.verify()
    if parent.sources() != read(parent.LOCK) or digest(parent.LOCK) != OLD:
        raise ValueError("Earlier paired assessment changed")


def packet():
    pool = CACHE / "pool"
    if not (pool / "allocation.json").exists():
        with patch.multiple(
            reserve, OUT=pool, CACHE=pool, TEST=TOWNS, choose=lambda towns: select(towns)
        ):
            reserve.reserve()
    return pool


def select(towns, choose=reserve.choose):
    for site in towns:
        count = {"Duebendorf": 23, "Gossau": 12}.get(site, 24)
        yield from choose([site], large=count, small=0)


def sources(folder=OUT):
    with patch.multiple(base, OUT=folder, CACHE=CACHE if folder == OUT else folder):
        yield from base.fresh()


def rank(a, prev):
    old, trial = prev["parent"], prev["review"]
    if old["proposal"] != trial["proposal"]:
        level = 0 if old["status"] == "edge_fit" else 1
    elif old["status"] == "edge_fit":
        level = 2
    elif old["status"] in ("edge", "review"):
        level = 3
    else:
        level = 4
    return level, a["code"]


def prepare():
    verify_parent()
    if (OUT / "allocation.json").exists():
        raise ValueError("Use a fresh allocation")
    pool = packet()
    packets = read(pool / "allocation.json")
    fit, _ = base.cal.load()
    previous = [
        *fit["fit"],
        *fit["validation"],
        *read(parent.FIRST / "allocation.json")["items"],
        *read(parent.OUT / "allocation.json")["items"],
        *read(base.PRIOR / "checks.json"),
    ]
    for key in ("tile", "uid", "sha"):
        if {r[key] for r in previous} & {r[key] for r in packets["items"]}:
            raise ValueError("Reused " + key)
    pack = base.weights()
    ranks = {}
    for a, p, rgb, z, near in sources(pool):
        g = reserve.G
        act = parent.route(p, rgb, g, near, base.run(p, rgb, g, z, near, pack))
        ranks[a["code"]] = rank(a, act)
    labels = {}
    for site in TOWNS:
        subset = [r for r in packets["items"] if r["site"] == site]
        for r in subset[:4]:
            labels[r["code"]] = "sample"
        for r in sorted(subset[4:], key=lambda a: ranks[a["code"]])[:4]:
            labels[r["code"]] = "challenge"
    keep = [r for r in packets["items"] if r["code"] in labels]
    if len(keep) != 32:
        raise ValueError("Unpaired sites")
    folder = CACHE / "blind"
    folder.mkdir(exist_ok=True)
    for i, r in enumerate(keep, 1):
        old = r["code"]
        r["stratum"] = labels[old]
        r["code"] = f"B{i:02d}"
        photo = pool / "blind" / (old + ".png")
        base.photo(photo, r["sha"])
        target = folder / (r["code"] + ".png")
        if not target.exists():
            target.write_bytes(photo.read_bytes())
        base.photo(target, r["sha"])
    save(
        OUT / "allocation.json",
        dict(
            items=keep,
            sources=packets["sources"],
            parent=OLD,
            pool=digest(pool / "allocation.json"),
            source=digest(Path(__file__)),
        ),
    )
    print("Reserved", len(keep), "on", len(set(r["tile"] for r in keep)), "sheets.")


if __name__ == "__main__":
    prepare()

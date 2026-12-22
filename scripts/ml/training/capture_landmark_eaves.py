"""Extract frozen features and detector positions. The catalog owns all split assignments."""

from pathlib import Path
from unittest.mock import patch

from . import capture_eave_observer as old
from . import capture_eave_pairs as parent
from .capture_eave_observer import digest, read

WORK = Path(".run/roof-model-loop/landmark-eaves")
OUT = Path("docs/roof-model-loops/landmark-eaves")
LOCK = parent.OUT / "decision.json"


def verify():
    if digest(LOCK) != "56003799459eeae2ea62aee3052754443ea9a5297130d8f6abefe6959887b104":
        raise ValueError("Wrong parent")
    for file, key in read(LOCK)["files"].items():
        if digest(file) != key:
            raise ValueError(file)
    parent.verify()
    catalog = read(WORK / "catalog.json")
    prior = read(old.OUT / "catalog.json")
    areas = []
    for k, r in (
        prior
        | read(parent.parent.WORK / "catalog.json")
        | read(parent.WORK / "catalog.json")
        | catalog
    ).items():
        if k in catalog:
            m = prior[k.rsplit("-", 2)[0]]
            if (
                any(m[a] != r[a] for a in ("source", "transform", "g", "role"))
                or digest(r["photo"]) != r["sha"]
            ):
                raise ValueError(k)
        x, dx, _, y, _, dy = r["transform"]
        c = r["crop"]
        x += dx * c["left"]
        y += dy * c["top"]
        q = x, y + dy * c["height"], x + dx * c["width"], y
        for a, b, s, t in areas:
            if min(s, q[2]) - max(a, q[0]) > 0.01 and min(t, q[3]) - max(b, q[1]) > 0.01:
                raise ValueError(k)
        areas.append(q)
    if len(catalog) != 50:
        raise ValueError("Wrong count")


if __name__ == "__main__":
    verify()

    # Ask for masks on both roles for uncertain-scene mining. The training/holdout manifest stays separate.
    def catalog(f):
        a = read(f)
        return (
            {k: {**r, "role": "check"} for k, r in a.items()} if f == WORK / "catalog.json" else a
        )

    with patch.object(old, "WORK", WORK), patch.object(old, "read", catalog):
        old.main()

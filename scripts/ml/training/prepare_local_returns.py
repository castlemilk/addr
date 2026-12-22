"""No labels are used to propose any surface."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import roof_local_setbacks as model
from . import inputs_local_returns as inp
from .reserve_local_returns import WORK, digest, read, save

CANDIDATES = WORK / "candidates.json"


def prepare(row):
    p, g, d = inp.load_case(row)
    offer = model.candidates(p, g, d)
    return {k: inp.source.dump(v) for k, v in offer.items()}


def propose():
    inp.init()
    groups = inp.observations()
    # The profile fit uses Python column loops. Keep the archive input order.
    with ThreadPoolExecutor(2) as pool:
        items = {}
        for k, rows in groups.items():
            items[k] = list(pool.map(prepare, rows))
            print(k, len(rows))
    save(
        CANDIDATES,
        dict(
            groups=items,
            files={str(f): digest(f) for f in (Path(__file__), Path(model.__file__), inp.INPUT)},
        ),
    )


def read_candidates():
    data = read(CANDIDATES)
    for f, h in data["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return data["groups"]


if __name__ == "__main__":
    propose()

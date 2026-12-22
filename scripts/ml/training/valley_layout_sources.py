"""Draw a separate hash sample on archived SWISSIMAGE, without opening scored folds."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from shapely.errors import GEOSException

from .. import roof_cover_registration, roof_form_router
from .. import roof_valley_choices as previous
from ..roof_return_boundary import refine
from . import evaluate_valley_choices as old
from . import wider_valley_sources as sources
from .roof_cover_drawings import pitched_input
from .terrace_rim_learning import photographed
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import CITIES, digest, read, write

WORK = Path(".run/valley-layouts")
OUT = Path("docs/mooroolbark-residential/valley-layouts")
FRESH = WORK / "fresh"
SALT = "valley-layouts-independent-400-v1"
PER_CITY = 100


def sample(city):
    archived = sources.WORK / city
    spec = read(archived / "source.json")
    dest = FRESH / city
    dest.mkdir(exist_ok=True, parents=True)
    for name in (
        "bern.citygml.zip",
        "survey-partitions.json",
        spec["tile"] + ".tif",
        spec["tile"] + ".roofs.json",
    ):
        if not (dest / name).exists():
            (dest / name).symlink_to((archived / name).resolve())
    # Discard buildings before sampling using the same outline-only eligibility rules.
    blocked = {
        r["id"]
        for path in (archived, old.prior.data.WORK / "confirmation" / city)
        for r in read(path / "inputs.json")
    }

    def without_previous(path):
        records = read(path)
        return (
            [t for t in records if t[0] not in blocked]
            if path.name.endswith(".roofs.json")
            else records
        )

    with patch.object(sources, "WORK", FRESH), patch.object(sources, "read", without_previous):
        sources.prepare((spec, PER_CITY, SALT, False))
    rows = read(dest / "inputs.json")
    if len(rows) != PER_CITY or blocked & {r["id"] for r in rows}:
        raise ValueError("Sample changed")
    return rows


def reserve():
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        rows = [r for batch in pool.map(sample, CITIES) for r in batch]
    blocked = read(old.prior.data.WORK / "confirmation/roster.json") + read(
        sources.WORK / "survey/roster.json"
    )
    for field in [lambda r: r["id"], lambda r: r["image"]["sha256"]]:
        unique = set(map(field, rows))
        if unique.intersection(map(field, blocked)) or len(unique) != len(rows):
            raise ValueError("Repeated building or photo")
    write(FRESH / "roster.json", rows)
    write(
        OUT / "sample.json",
        dict(
            salt=SALT,
            roofs=len(rows),
            rosterSha=digest(FRESH / "roster.json"),
            cities={
                c: dict(
                    source=read(FRESH / c / "source.json"),
                    answers=digest(FRESH / c / "answers.json"),
                )
                for c in CITIES
            },
            inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
        ),
    )


def before(row):
    # This stage has only the registered photograph, scale and boundary.
    dest = FRESH / "graphs" / (row["id"] + ".json")
    if dest.exists() and read(dest)["sha"] == row["image"]["sha256"]:
        return row["id"], digest(dest)
    roof, g, photo, optics, _ = photographed(row)
    frame = dict(g=g, photo=row["image"]["sha256"], **row["eave"])

    def pitched():
        return roof_cover_registration.resolve(
            photo, roof, g, pitched_input(frame, photo, roof), optics=optics
        )

    try:
        graph = roof_form_router.draw(
            photo,
            roof,
            g,
            pitched,
            optics=optics,
            include_wing_spans="paired-valleys",
            source_photo=frame["photo"],
        )
        pair = previous.base.pairs
        graph = pair.previous.drawing(graph, photo, roof, g)
        graph = pair.drawing(graph, photo, roof, g)
        graph = refine(graph, photo, previous.base.first.active(roof, graph), g)
        graph = previous.drawing(graph, photo, roof, g)
    except (GEOSException, ValueError) as exc:
        if isinstance(exc, ValueError) and "structural prior failed validation" not in str(exc):
            raise
        # A failed drawing is scored as blank on both arms, never dropped.
        graph = dict(lines=[], roofFaces=[], visibleSeams=[], source="abstain", error=str(exc))
    write(dest, dict(id=row["id"], sha=frame["photo"], graph=graph))
    return row["id"], digest(dest)


def collect():
    if not (OUT / "sample.json").exists():
        reserve()
    if digest(FRESH / "roster.json") != read(OUT / "sample.json")["rosterSha"]:
        raise ValueError("Sample changed")
    reference = old.fingerprint()
    roster = read(FRESH / "roster.json")
    (FRESH / "graphs").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6, initializer=initialise_runtime) as pool:
        files = {}
        for i, (uid, signature) in enumerate(pool.map(before, roster), 1):
            files[uid] = signature
            if i % 25 == 0:
                print(i, "baseline drawings", flush=True)
    if reference != old.fingerprint():
        raise ValueError("Baseline changed")
    write(FRESH / "graphs/seal.json", dict(code=reference, drawings=files))


if __name__ == "__main__":
    collect()

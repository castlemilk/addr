"""Draw a separate hash sample on archived SWISSIMAGE, without opening scored folds."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

from shapely.errors import GEOSException

from .. import roof_cover_registration, roof_form_router
from .. import roof_valley_choices as previous
from ..roof_return_boundary import refine
from . import evaluate_valley_choices as old
from . import evaluate_valley_layouts as layouts
from . import valley_layout_sources as layout_src
from . import wider_valley_sources as sources
from .roof_cover_drawings import pitched_input
from .terrace_rim_learning import photographed
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import CITIES, digest, read, write

WORK = Path(".run/valley-release")
OUT = Path("docs/mooroolbark-residential/valley-release")
SCREEN = WORK / "fresh"
FRESH = WORK / "check"
SALT = "valley-release-independent-400-v2"
CONFIRM = WORK / "confirmation"
SAMPLES = {
    SCREEN: ("sample.json", "valley-release-independent-400-v1", 100, ()),
    FRESH: ("check-sample.json", SALT, 100, (SCREEN,)),
    CONFIRM: ("confirmation-sample.json", "valley-release-independent-160-v1", 40, (SCREEN, FRESH)),
}


def sample(city, folder, salt):
    archived = sources.WORK / city
    spec = read(archived / "source.json")
    dest = folder / city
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
        for path in (archived, layout_src.FRESH / city, old.prior.data.WORK / "confirmation" / city)
        for r in read(path / "inputs.json")
    }

    _, _, count, previous_samples = SAMPLES[folder]
    for earlier in previous_samples:
        blocked.update(r["id"] for r in read(earlier / city / "inputs.json"))

    def without_previous(path):
        records = read(path)
        return (
            [t for t in records if t[0] not in blocked]
            if path.name.endswith(".roofs.json")
            else records
        )

    with patch.object(sources, "WORK", folder), patch.object(sources, "read", without_previous):
        sources.prepare((spec, count, salt, False))
    rows = read(dest / "inputs.json")
    if (count is not None and len(rows) != count) or blocked & {r["id"] for r in rows}:
        raise ValueError("Sample changed")
    return rows


def reserve(folder, manifest, salt):
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        rows = [
            r
            for batch in pool.map(partial(sample, folder=folder, salt=salt), CITIES)
            for r in batch
        ]
    blocked = (
        read(layout_src.FRESH / "roster.json")
        + read(old.prior.data.WORK / "confirmation/roster.json")
        + read(sources.WORK / "survey/roster.json")
        + [r for earlier in SAMPLES[folder][3] for r in read(earlier / "roster.json")]
    )
    for field in [lambda r: r["id"], lambda r: r["image"]["sha256"]]:
        unique = set(map(field, rows))
        if unique.intersection(map(field, blocked)) or len(unique) != len(rows):
            raise ValueError("Repeated building or photo")
    write(folder / "roster.json", rows)
    record = dict(
        salt=salt,
        roofs=len(rows),
        rosterSha=digest(folder / "roster.json"),
        cities={
            c: dict(
                source=read(folder / c / "source.json"),
                answers=digest(folder / c / "answers.json"),
            )
            for c in CITIES
        },
        inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
    )
    if manifest.exists():
        if read(manifest) != record:
            raise ValueError("Different sample")
    else:
        write(manifest, record)


def before(row, folder=FRESH):
    # This stage has only the registered photograph, scale and boundary.
    dest = folder / "graphs" / (row["id"] + ".json")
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
        graph = layouts.model.drawing(graph, photo, roof, g)
    except (GEOSException, ValueError) as exc:
        if isinstance(exc, ValueError) and "structural prior failed validation" not in str(exc):
            raise
        # A failed drawing is scored as blank on both arms, never dropped.
        graph = dict(lines=[], roofFaces=[], visibleSeams=[], source="abstain", error=str(exc))
    write(dest, dict(id=row["id"], sha=frame["photo"], graph=graph))
    return row["id"], digest(dest)


def collect(folder):
    name, salt, _, _ = SAMPLES[folder]
    manifest = OUT / name
    if not (folder / "roster.json").exists():
        reserve(folder, manifest, salt)
    if digest(folder / "roster.json") != read(manifest)["rosterSha"]:
        raise ValueError("Sample changed")
    reference = layouts.fingerprint()
    roster = read(folder / "roster.json")
    (folder / "graphs").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(9, initializer=initialise_runtime) as pool:
        files = {}
        for i, (uid, signature) in enumerate(pool.map(partial(before, folder=folder), roster), 1):
            files[uid] = signature
            if i % 25 == 0:
                print(i, "baseline drawings", flush=True)
    if reference != layouts.fingerprint():
        raise ValueError("Baseline changed")
    write(folder / "graphs/seal.json", dict(code=reference, drawings=files))


if __name__ == "__main__":
    collect(SCREEN)
    collect(FRESH)
    collect(CONFIRM)

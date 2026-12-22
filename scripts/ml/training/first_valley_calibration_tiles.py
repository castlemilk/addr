"""Restore the four additional development tiles from their pinned official survey and aerial."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from . import first_valley_sources as data
from . import swiss_valley_labels as survey
from .validate_valley_geographies import read, write


def prepare(task):
    reference, pin = task
    folder = data.WORK / "bay-calibration" / reference
    folder.mkdir(parents=True, exist_ok=True)
    tile = pin["tile"]
    parent = data.terrace_samples.bank.source_sets()[reference]
    archived = Path(parent["folder"]) / "bern.citygml.zip"
    mesh = folder / "bern.citygml.zip"
    if not mesh.exists() and archived.is_file():
        mesh.symlink_to(archived.resolve())
    manifest = folder / "pinned-source.json"
    write(manifest, dict(buildings=pin["survey"], tiles={tile: pin["primary"]}))
    with patch.object(survey, "MANIFEST", manifest):
        survey.sources(folder, fetch=True)
        seal = folder / "survey-partitions.json"
        part = folder / (tile + ".roofs.json")
        cached = read(seal) if seal.exists() else {}
        if (
            cached.get("source") == pin["survey"]["sha256"]
            and part.exists()
            and tile in cached.get("partitions", {})
        ):
            survey.verify(part, dict(sha256=cached["partitions"][tile]))
        else:
            survey.ensure_partitions(folder)
    write(folder / "selected.json", dict(folder=str(folder), **pin))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(prepare, read(data.OUT / "development-sources.json").items()))

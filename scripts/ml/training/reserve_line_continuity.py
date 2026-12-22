"""Freeze the first northward tile and its corresponding official 2021 Swiss city-model sheet."""

import json
from urllib.request import Request, urlopen

from ..scene_training import atomic_json
from . import swiss_valley_labels as survey
from . import valley_review_confirmation as source

MANIFEST = source.SEALED_SWISS.with_name("bern-2021-fold-continuity-confirmation.json")
AREAS = ("2597-1200", "2598-1200", "2595-1201")
SURVEY_SHEET = "1166-23"
DIRECTORY = source.WORK.parent / "roof-line-continuity-v12/independent-bern-1166-23"


def asset(url):
    with urlopen(Request(url, method="HEAD"), timeout=45) as response:
        checksum = response.headers["x-amz-meta-sha256"]
    if not checksum or len(checksum) != 64:
        raise ValueError("Missing source checksum")
    return {"url": url, "sha256": checksum}


def reserve():
    for p in MANIFEST.parent.glob("bern-2021*.json"):
        if p != MANIFEST and set(AREAS) & json.loads(p.read_bytes()).get("tiles", {}).keys():
            raise ValueError("Continuity test geography was previously registered")
    if not MANIFEST.exists():
        template = json.loads(source.WEST_BERN.read_bytes())
        image = template["tiles"]["2597-1198"]["url"]
        gml = template["buildings"]["url"].replace("1166-41", SURVEY_SHEET)
        atomic_json(
            MANIFEST,
            {
                **template,
                "buildings": asset(gml),
                "tiles": {
                    a: {**asset(image.replace("2597-1198", a)), "split": "test"} for a in AREAS
                },
            },
        )
    registration = json.loads(MANIFEST.read_bytes())
    if (
        set(registration["tiles"]) != set(AREAS)
        or SURVEY_SHEET not in registration["buildings"]["url"]
    ):
        raise ValueError("Unexpected survey sheet or reserved imagery")
    previous = survey.MANIFEST
    try:
        survey.MANIFEST = MANIFEST
        survey.sources(DIRECTORY, fetch=True)
        survey.ensure_partitions(DIRECTORY)
    finally:
        survey.MANIFEST = previous
    if not any(json.loads((DIRECTORY / (a + ".roofs.json")).read_bytes()) for a in AREAS):
        raise ValueError("No surveyed roof was in the reserved area")


if __name__ == "__main__":
    reserve()
